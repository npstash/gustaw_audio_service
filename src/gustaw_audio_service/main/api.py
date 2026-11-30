"""The HTTP API of the service with aiohttp (DESIGN, section 6.1.1).

Api holds the transcription service, the job store and the model list. Its middleware answers
each error with the OpenAI error form and writes one log line for each request. The log line
has no audio and no transcript text. Run the application with handler_cancellation: a client
that closes the connection then cancels its handler, and the handler cancels its request.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping

from aiohttp import web

from gustaw_audio_service.config import Config
from gustaw_audio_service.main.errors import (
    INVALID_REQUEST,
    SERVER_ERROR,
    JobNotFoundError,
    RequestCancelledError,
    RequestListFullError,
    ServiceError,
    ServiceStoppingError,
    UploadTooLargeError,
)
from gustaw_audio_service.main.forms import ApiForm, body_limit_bytes, read_form, upload_limit_bytes
from gustaw_audio_service.main.jobs import JobStore
from gustaw_audio_service.main.responses import (
    JsonObject,
    configuration_capabilities,
    error_body,
    format_result,
    model_entries,
    service_error,
)
from gustaw_audio_service.main.transcription import RequestHandle, TranscriptionService
from gustaw_audio_service.main.worker_pool import WorkerPool

TRANSCRIPTIONS_PATH: str = "/v1/audio/transcriptions"
JOBS_PATH: str = "/v1/audio/jobs"
JOB_PATH: str = "/v1/audio/jobs/{id}"
MODELS_PATH: str = "/v1/models"
RETRY_AFTER_HEADER: str = "Retry-After"
# The codes of the error form for the HTTP errors of aiohttp, e.g. a path with no operation.
HTTP_ERROR_CODES: Mapping[int, str] = {404: "unknown_url", 405: "method_not_allowed"}
HTTP_ERROR_CODE: str = "http_error"
# The status in the log line of a request whose client closed the connection.
CANCELLED_STATUS: str = "cancelled"

_log = logging.getLogger(__name__)

type Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


class _HttpError(ServiceError):
    """An HTTP error of aiohttp in the error form."""

    def __init__(self, error: web.HTTPException) -> None:
        super().__init__(error.reason)
        self.status = error.status
        self.error_type = INVALID_REQUEST if error.status < 500 else SERVER_ERROR
        self.code = HTTP_ERROR_CODES.get(error.status, HTTP_ERROR_CODE)


def error_response(error: ServiceError) -> web.Response:
    """Return the answer of the error: its status and the error form, with Retry-After for 429."""
    headers: dict[str, str] = {}
    if isinstance(error, RequestListFullError):
        headers[RETRY_AFTER_HEADER] = str(error.retry_after_s)
    return web.json_response(error_body(error), status=error.status, headers=headers)


class Api:
    """The operations of section 6.1.1 over the transcription service and the job store.

    created is the start time of the service in Unix seconds, for the model list.
    """

    def __init__(
        self,
        config: Config,
        service: TranscriptionService,
        pool: WorkerPool,
        jobs: JobStore,
        created: int | None = None,
    ) -> None:
        self._service = service
        self._jobs = jobs
        self._max_upload_mb = config.decode.max_upload_mb
        self._stopping = False
        worker_capabilities = {item: pool.capabilities(item) for item in pool.configuration_ids}
        self._models = model_entries(
            config.configurations,
            configuration_capabilities(config.configurations, worker_capabilities),
            config.selection.default_engine,
            int(time.time()) if created is None else created,
        )

    def application(self) -> web.Application:
        """Return the aiohttp application with the routes and the middleware."""
        app = web.Application(middlewares=[self._middleware], client_max_size=body_limit_bytes(self._max_upload_mb))
        app.router.add_post(TRANSCRIPTIONS_PATH, self.transcriptions)
        app.router.add_post(JOBS_PATH, self.create_job)
        app.router.add_get(JOB_PATH, self.get_job)
        app.router.add_delete(JOB_PATH, self.delete_job)
        app.router.add_get(MODELS_PATH, self.models)
        return app

    def close(self) -> None:
        """Stop the service: answer each new request with 503, cancel each request and remove each job."""
        self._stopping = True
        self._jobs.close()
        self._service.close()

    @web.middleware
    async def _middleware(self, request: web.Request, handler: Handler) -> web.StreamResponse:
        started = time.monotonic()
        status: str = "500"
        try:
            try:
                if self._stopping:
                    raise ServiceStoppingError()
                response = await handler(request)
            except ServiceError as error:
                response = error_response(error)
            except web.HTTPRequestEntityTooLarge:
                response = error_response(UploadTooLargeError(upload_limit_bytes(self._max_upload_mb)))
            except web.HTTPException as error:
                response = error_response(_HttpError(error))
            except asyncio.CancelledError:
                status = CANCELLED_STATUS
                raise
            except Exception as error:
                _log.error("%s %s: internal error", request.method, request.path, exc_info=error)
                response = error_response(service_error(error))
            status = str(response.status)
            return response
        finally:
            _log.info("%s %s %s %.3f s", request.method, request.path, status, time.monotonic() - started)

    async def _submit(self, form: ApiForm) -> RequestHandle:
        # A handler that started before close reads its form after close.
        if self._stopping:
            raise ServiceStoppingError()
        return await self._service.submit(form.upload, form.form)

    async def transcriptions(self, request: web.Request) -> web.Response:
        """POST /v1/audio/transcriptions: the result when each chunk is done."""
        form = await read_form(request, self._max_upload_mb)
        handle = await self._submit(form)
        try:
            transcript = await handle.result()
        except asyncio.CancelledError:
            # The client closed the connection.
            handle.cancel()
            raise
        except RequestCancelledError:
            # Only close cancels a request whose client waits.
            raise ServiceStoppingError() from None
        return web.json_response(format_result(transcript, handle.configurations, form.response_format))

    async def create_job(self, request: web.Request) -> web.Response:
        """POST /v1/audio/jobs: 202 with the job at once."""
        form = await read_form(request, self._max_upload_mb)
        handle = await self._submit(form)
        job = self._jobs.add(handle, form.response_format)
        return web.json_response(job.to_json(), status=202, headers={"Location": f"{JOBS_PATH}/{job.id}"})

    async def get_job(self, request: web.Request) -> web.Response:
        """GET /v1/audio/jobs/{id}: the job, else 404 job_not_found."""
        job_id = request.match_info["id"]
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return web.json_response(job.to_json())

    async def delete_job(self, request: web.Request) -> web.Response:
        """DELETE /v1/audio/jobs/{id}: cancel the request if it is not done, and remove the job."""
        job_id = request.match_info["id"]
        job = self._jobs.remove(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        job.handle.cancel()
        body: JsonObject = {"id": job.id, "object": "audio.job.deleted", "deleted": True}
        return web.json_response(body)

    async def models(self, request: web.Request) -> web.Response:
        """GET /v1/models: the allowed configurations and auto."""
        return web.json_response(self._models)
