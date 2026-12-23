"""Loop-local shared tasks with bounded concurrency and last-waiter cancellation."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

T = TypeVar("T")


@dataclass
class _InflightEntry(Generic[T]):
    task: asyncio.Task[T]
    waiters: int = 0


class SingleFlight(Generic[T]):
    def __init__(self, limit: int) -> None:
        self._slots = asyncio.Semaphore(limit)
        self._inflight: dict[str, _InflightEntry[T]] = {}
        self._active: set[asyncio.Task[T]] = set()
        self._closed = False

    def _finished(self, task: asyncio.Task[T]) -> None:
        self._active.discard(task)
        if not task.cancelled():
            task.exception()

    async def _share(self, key: str, fill: Callable[[], Coroutine[Any, Any, T]]) -> T:
        if self._closed:
            raise RuntimeError("Cache manager is closed")
        entry = self._inflight.get(key)
        if entry is None or entry.task.done():
            task = asyncio.create_task(fill(), name=f"{type(self).__name__}-{key}")
            self._active.add(task)
            task.add_done_callback(self._finished)
            entry = _InflightEntry(task)
            self._inflight[key] = entry
        entry.waiters += 1
        try:
            return await asyncio.shield(entry.task)
        finally:
            entry.waiters -= 1
            if not entry.waiters and self._inflight.get(key) is entry:
                del self._inflight[key]
                if not entry.task.done():
                    entry.task.cancel()

    async def aclose(self) -> None:
        self._closed = True
        tasks = list(self._active)
        self._inflight.clear()
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
