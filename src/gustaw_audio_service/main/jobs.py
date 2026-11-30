"""The job store: the jobs and their results, in memory (DESIGN, section 6.1.1, "Jobs").

A job holds the request handle of the transcription. A task of each job waits for the end of the
request. It then keeps the job for JOB_RESULT_TTL and removes it. A restart of the service loses
each job.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable

from gustaw_audio_service.main.clock import Clock, LoopClock
from gustaw_audio_service.main.errors import RequestCancelledError
from gustaw_audio_service.main.responses import (
    JsonObject,
    ResponseFormat,
    error_object,
    format_result,
    service_error,
)
from gustaw_audio_service.main.transcription import RequestHandle, RequestState

JOB_PREFIX: str = "job_"
JOB_OBJECT: str = "audio.job"

_log = logging.getLogger(__name__)


def new_job_id() -> str:
    """Return JOB_PREFIX and a random UUID in hex."""
    return f"{JOB_PREFIX}{uuid.uuid4().hex}"


class Job:
    """One job: the handle of its request, the response format and the time of the request."""

    def __init__(self, job_id: str, handle: RequestHandle, response_format: ResponseFormat, created_at: int) -> None:
        self.id = job_id
        self.handle = handle
        self.response_format = response_format
        self.created_at = created_at

    def to_json(self) -> JsonObject:
        """Return the Job object of the api."""
        handle = self.handle
        result: JsonObject | None = None
        error: JsonObject | None = None
        status = handle.status
        if status is RequestState.DONE:
            transcript = handle.transcript
            if transcript is not None:
                result = format_result(transcript, handle.configurations, self.response_format)
        elif status is RequestState.FAILED and handle.error is not None:
            error = error_object(service_error(handle.error))
        return {
            "id": self.id,
            "object": JOB_OBJECT,
            "status": status.value,
            "created_at": self.created_at,
            "chunks_done": handle.chunks_done,
            "chunks_total": handle.chunks_total,
            "result": result,
            "error": error,
        }


class JobStore(ABC):
    """Store, read and delete a job. Use it in the event loop of the main process."""

    @abstractmethod
    def add(self, handle: RequestHandle, response_format: ResponseFormat) -> Job:
        """Store a new job for the request handle and return it."""

    @abstractmethod
    def get(self, job_id: str) -> Job | None:
        """Return the job, or None for an unknown ID."""

    @abstractmethod
    def remove(self, job_id: str) -> Job | None:
        """Remove the job and return it, or None for an unknown ID. The call does not cancel the request."""

    @abstractmethod
    def close(self) -> None:
        """Remove each job. The call does not cancel the requests."""


class MemoryJobStore(JobStore):
    """The jobs in memory. ttl_s is JOB_RESULT_TTL. wall_time gives the Unix time for created_at."""

    def __init__(self, ttl_s: float, clock: Clock | None = None, wall_time: Callable[[], float] = time.time) -> None:
        self._ttl_s = ttl_s
        self._clock = clock if clock is not None else LoopClock()
        self._wall_time = wall_time
        self._jobs: dict[str, Job] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def __len__(self) -> int:
        return len(self._jobs)

    def add(self, handle: RequestHandle, response_format: ResponseFormat) -> Job:
        job = Job(new_job_id(), handle, response_format, int(self._wall_time()))
        self._jobs[job.id] = job
        self._tasks[job.id] = asyncio.create_task(self._keep(job))
        return job

    async def _keep(self, job: Job) -> None:
        """Wait for the end of the request, then keep the job for JOB_RESULT_TTL and remove it.

        A cancelled request removes its job at once.
        """
        try:
            try:
                await job.handle.result()
            except RequestCancelledError:
                return
            except Exception as error:
                if service_error(error) is not error:
                    _log.error("job %s failed with an internal error", job.id, exc_info=error)
            await self._clock.sleep(self._ttl_s)
        finally:
            if self._jobs.get(job.id) is job:
                del self._jobs[job.id]
                self._tasks.pop(job.id, None)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def remove(self, job_id: str) -> Job | None:
        job = self._jobs.pop(job_id, None)
        task = self._tasks.pop(job_id, None)
        if task is not None:
            task.cancel()
        return job

    def close(self) -> None:
        for job_id in list(self._jobs):
            self.remove(job_id)
