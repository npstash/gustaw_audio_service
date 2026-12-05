"""The errors of a request that the api answers with the error form (DESIGN, section 6.1.1, "Errors").

Each ServiceError has the HTTP status, the `type` and the `code` of the table in DESIGN. The api
maps each one 1:1 to its answer. The api answers each other error with InternalServerError.
"""
from __future__ import annotations

from gustaw_audio_service.shared import ChunkFailedError

INVALID_REQUEST: str = "invalid_request_error"
RATE_LIMIT: str = "rate_limit_error"
SERVER_ERROR: str = "server_error"


class ServiceError(Exception):
    """An error with an answer of section 6.1.1. param is the name of the form field, or None."""

    status: int = 500
    error_type: str = SERVER_ERROR
    code: str = "server_error"

    def __init__(self, message: str, param: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.param = param


class InvalidValueError(ServiceError):
    """A missing or bad field: 400 invalid_value."""

    status = 400
    error_type = INVALID_REQUEST
    code = "invalid_value"


class UploadTooLargeError(ServiceError):
    """An upload over MAX_UPLOAD: 413 upload_too_large."""

    status = 413
    error_type = INVALID_REQUEST
    code = "upload_too_large"

    def __init__(self, limit_bytes: int) -> None:
        super().__init__(f"the upload is larger than {limit_bytes} bytes", "file")
        self.limit_bytes = limit_bytes


class RequestMemoryError(ServiceError):
    """The upload or the decoded audio does not fit into the free memory of the request list: 413 request_memory_exceeded."""

    status = 413
    error_type = INVALID_REQUEST
    code = "request_memory_exceeded"

    def __init__(self, free_bytes: int) -> None:
        super().__init__(f"the request needs more than the free memory of the request list ({free_bytes} bytes)", "file")
        self.free_bytes = free_bytes


class JobNotFoundError(ServiceError):
    """A job ID that is not in the job store: 404 job_not_found."""

    status = 404
    error_type = INVALID_REQUEST
    code = "job_not_found"

    def __init__(self, job_id: str) -> None:
        super().__init__(f"the job {job_id!r} does not exist")
        self.job_id = job_id


class ModelNotFoundError(ServiceError):
    """A model that is not auto, not default and not a configuration, or with no candidate: 404 model_not_found."""

    status = 404
    error_type = INVALID_REQUEST
    code = "model_not_found"

    def __init__(self, model: str) -> None:
        super().__init__(f"the model {model!r} does not exist", "model")
        self.model = model


class RequestListFullError(ServiceError):
    """The request list is full: 429 request_list_full with the header Retry-After."""

    status = 429
    error_type = RATE_LIMIT
    code = "request_list_full"

    def __init__(self, retry_after_s: int) -> None:
        super().__init__(f"the request list is full; try again in {retry_after_s} s")
        self.retry_after_s = retry_after_s


class DecodeFailedError(ServiceError):
    """The decoder cannot read the upload: 400 decode_failed."""

    status = 400
    error_type = INVALID_REQUEST
    code = "decode_failed"

    def __init__(self, detail: str) -> None:
        super().__init__(f"the audio cannot be decoded: {detail}", "file")
        self.detail = detail


class RequestChunkFailedError(ServiceError):
    """A chunk of the request failed, also after the retry of the worker pool: 500 chunk_failed."""

    status = 500
    error_type = SERVER_ERROR
    code = "chunk_failed"

    def __init__(self, cause: ChunkFailedError) -> None:
        super().__init__(str(cause))
        self.cause = cause


class RequestCancelledError(Exception):
    """The request was cancelled. It has no answer: the client closed the connection or deleted the job."""


class InternalServerError(ServiceError):
    """An error of a request that is not a ServiceError, e.g. WorkerPoolStoppedError: 500 internal_error."""

    status = 500
    error_type = SERVER_ERROR
    code = "internal_error"

    def __init__(self, cause: BaseException) -> None:
        super().__init__(f"internal error: {type(cause).__name__}")
        self.cause = cause


class ServiceStoppingError(ServiceError):
    """The service stops and accepts no request: 503 service_stopping."""

    status = 503
    error_type = SERVER_ERROR
    code = "service_stopping"

    def __init__(self) -> None:
        super().__init__("the service stops")
