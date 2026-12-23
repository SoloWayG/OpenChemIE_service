from __future__ import annotations

from typing import Any


class DockingServiceError(Exception):
    """Base typed error with HTTP status code and machine-readable error_code."""

    status_code: int = 500
    error_code: str = "docking_internal_error"
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}


class InputValidationError(DockingServiceError):
    status_code = 422
    error_code = "invalid_input"
    retryable = False


class LigandPrepError(DockingServiceError):
    status_code = 400
    error_code = "ligand_prep_failed"
    retryable = False


class ReceptorFetchError(DockingServiceError):
    status_code = 502
    error_code = "receptor_fetch_failed"
    retryable = True


class ReceptorNotFoundError(DockingServiceError):
    status_code = 404
    error_code = "receptor_not_found"
    retryable = False


class ReceptorPrepError(DockingServiceError):
    status_code = 400
    error_code = "receptor_prep_failed"
    retryable = False


class PocketDetectionError(DockingServiceError):
    status_code = 400
    error_code = "pocket_detection_failed"
    retryable = False


class EngineUnavailableError(DockingServiceError):
    status_code = 503
    error_code = "engine_unavailable"
    retryable = True


class EngineRuntimeError(DockingServiceError):
    status_code = 502
    error_code = "engine_runtime_failed"
    retryable = True


class EngineTimeoutError(DockingServiceError):
    status_code = 504
    error_code = "engine_timeout"
    retryable = True


class CapacityExceededError(DockingServiceError):
    status_code = 429
    error_code = "queue_full"
    retryable = True


class JobNotFoundError(DockingServiceError):
    status_code = 404
    error_code = "job_not_found"
    retryable = False


class IdempotencyConflictError(DockingServiceError):
    status_code = 409
    error_code = "idempotency_conflict"
    retryable = False
