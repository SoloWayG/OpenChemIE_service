from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> Settings:
    return Settings(
        cache_dir=tmp_path / "cache",
        work_root=tmp_path / "work",
        run_gpu_self_test=False,
        job_timeout_seconds=30.0,
    )
