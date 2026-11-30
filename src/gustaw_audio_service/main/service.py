"""The transcription of one request from its acceptance to its result (DESIGN, sections 6.1.3 and 6.2.6).

submit selects the configuration and adds the request to the request list. A task of the request
decodes and splits the audio. The chunk scheduler then gives each free slot a chunk. Each chunk
runs on the worker pool in a task. After the last chunk result, the merger gives the transcript.
The decoded audio is closed when the request ends: done, failed or cancelled.
"""
from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Mapping, Sequence

from gustaw_audio_service.config import Config, EngineConfig, SelectionConfig
from gustaw_audio_service.main.chunks import Chunk
from gustaw_audio_service.main.clock import Clock, LoopClock
from gustaw_audio_service.main.decoder import DecodeError, Decoder
from gustaw_audio_service.main.errors import (
    DecodeFailedError,
    InvalidValueError,
    RequestCancelledError,
    RequestChunkFailedError,
)
from gustaw_audio_service.main.merger import Merger, MergeWarning, Transcript
from gustaw_audio_service.main.requests import Phase, Request, RequestList
from gustaw_audio_service.main.scheduler import ChunkScheduler
from gustaw_audio_service.main.selection import BACKEND_ORDER, Selection, parse_preferences, select
from gustaw_audio_service.main.splitter import Splitter
from gustaw_audio_service.main.transcription import (
    RequestHandle,
    RequestState,
    TranscriptionForm,
    TranscriptionService,
)
from gustaw_audio_service.main.worker_pool import WorkerPool
from gustaw_audio_service.shared import Audio, ChunkFailedError, ChunkResult, FailureReason

# The code of the warning for a prompt that a configuration of the request does not support.
PROMPT_IGNORED: str = "prompt_ignored"


class _Handle(RequestHandle):
    def __init__(self, service: ScheduledTranscriptionService, request: Request) -> None:
        self._service = service
        self._request = request

    @property
    def selection(self) -> Selection:
        return self._request.selection

    @property
    def status(self) -> RequestState:
        return self._request.state

    @property
    def cancelled(self) -> bool:
        return self._request.cancelled

    @property
    def chunks_done(self) -> int:
        return len(self._request.results)

    @property
    def chunks_total(self) -> int | None:
        return self._request.chunks_total

    @property
    def configurations(self) -> Sequence[str]:
        return tuple(self._request.configurations)

    @property
    def error(self) -> Exception | None:
        return self._request.error

    @property
    def transcript(self) -> Transcript | None:
        return self._request.transcript if self._request.state is RequestState.DONE else None

    async def result(self) -> Transcript:
        await self._request.ended.wait()
        if self._request.cancelled:
            raise RequestCancelledError()
        if self._request.error is not None:
            raise self._request.error
        if self._request.transcript is None:
            raise RuntimeError("the request ended with no transcript")
        return self._request.transcript

    def cancel(self) -> None:
        self._service.cancel(self._request)


class ScheduledTranscriptionService(TranscriptionService):
    """The service with one request list and one chunk scheduler over the worker pool.

    configurations are the allowed configurations. Each configuration with a backend must have a
    worker of the pool, else ValueError. grace_s is PERFORMANCE_PREFERENCE_REQUEST_GRACE.
    """

    def __init__(
        self,
        configurations: Mapping[str, EngineConfig],
        defaults: SelectionConfig,
        requests: RequestList,
        grace_s: float,
        decoder: Decoder,
        splitter: Splitter,
        merger: Merger,
        pool: WorkerPool,
        clock: Clock | None = None,
    ) -> None:
        self._configurations = configurations
        self._defaults = defaults
        self._requests = requests
        self._clock = clock if clock is not None else LoopClock()
        self._scheduler = ChunkScheduler(requests, grace_s, self._clock)
        self._decoder = decoder
        self._splitter = splitter
        self._merger = merger
        self._pool = pool
        workers = set(pool.configuration_ids)
        for item in configurations.values():
            if item.backend is not None and item.id not in workers:
                raise ValueError(f"the worker pool has no worker for the configuration {item.id!r}")
        self._tasks: set[asyncio.Task[None]] = set()
        self._prepare_tasks: dict[Request, asyncio.Task[None]] = {}
        self._grace_timer: asyncio.Task[None] | None = None
        self._dispatching = False
        self._dispatch_again = False
        self._closed = False

    @classmethod
    def from_config(
        cls,
        config: Config,
        decoder: Decoder,
        splitter: Splitter,
        merger: Merger,
        pool: WorkerPool,
        clock: Clock | None = None,
    ) -> ScheduledTranscriptionService:
        """Make the service with the values of the configuration file."""
        return cls(
            configurations=config.configurations,
            defaults=config.selection,
            requests=RequestList(
                config.requests.limit, config.requests.non_performance_limit, config.requests.retry_after_s
            ),
            grace_s=config.scheduler.performance_preference_request_grace_s,
            decoder=decoder,
            splitter=splitter,
            merger=merger,
            pool=pool,
            clock=clock,
        )

    @property
    def requests(self) -> RequestList:
        """Return the request list."""
        return self._requests

    @property
    def scheduler(self) -> ChunkScheduler:
        return self._scheduler

    def _task(self, task: asyncio.Task[None]) -> asyncio.Task[None]:
        """Hold a reference to the task until it ends."""
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def submit(self, upload: bytes, form: TranscriptionForm) -> RequestHandle:
        if self._closed:
            raise RuntimeError("the service is closed")
        labels = parse_preferences(form.preferences)
        selection = select(self._configurations, self._defaults, form.model, labels)
        self._check_language(selection, form.language)
        request = self._requests.add(selection, form.language, form.prompt)
        self._prepare_tasks[request] = self._task(asyncio.create_task(self._prepare(request, upload)))
        return _Handle(self, request)

    def _check_language(self, selection: Selection, language: str | None) -> None:
        """Raise InvalidValueError if a configuration of the selection does not accept the language."""
        if language is None:
            return
        for configuration_id in dict.fromkeys(selection.workers.values()):
            known = self._pool.languages(configuration_id)
            if known is not None and language not in known:
                raise InvalidValueError(
                    f"the configuration {configuration_id!r} does not know the language {language!r}", "language"
                )

    async def _prepare(self, request: Request, upload: bytes) -> None:
        """Decode and split the audio of the request. The request is then ready for the scheduler."""
        try:
            try:
                audio = await self._decoder.decode(upload)
            except DecodeError as error:
                self._fail(request, DecodeFailedError(error.detail))
                return
            except Exception as error:
                self._fail(request, error)
                return
            del upload
            request.audio = audio
            if not request.active:
                request.close_audio()
                return
            request.phase = Phase.SPLITTING
            try:
                chunks = await self._splitter.split(audio, request.selection.max_chunk_s)
            except Exception as error:
                if not request.active:
                    request.close_audio()
                self._fail(request, error)
                return
            if not request.active:
                # cancel does not close the audio during the split: close it now.
                request.close_audio()
                return
            if not chunks:
                self._fail(request, ValueError("the splitter gave no chunks"))
                return
            request.set_chunks(chunks)
        finally:
            self._prepare_tasks.pop(request, None)
        self._dispatch()

    def _dispatch(self) -> None:
        """Start a chunk on each free slot for which the scheduler selects a request."""
        if self._dispatching:
            self._dispatch_again = True
            return
        self._dispatching = True
        try:
            self._dispatch_again = True
            while self._dispatch_again:
                self._dispatch_again = False
                for backend in BACKEND_ORDER:
                    request = self._scheduler.next_request(backend)
                    if request is not None:
                        self._start_chunk(backend, request)
        finally:
            self._dispatching = False
        self._arm_grace_timer()

    def _start_chunk(self, backend: str, request: Request) -> None:
        chunk = request.pending.popleft()
        configuration_id = request.selection.workers[backend]
        try:
            if request.audio is None:
                raise RuntimeError("the request has no audio")
            audio = request.audio.read(chunk)
        except Exception as error:
            self._fail(request, error)
            return
        self._scheduler.start(backend, request)
        if request.state is RequestState.QUEUED:
            request.state = RequestState.RUNNING
        self._task(asyncio.create_task(self._run_chunk(backend, request, chunk, configuration_id, audio)))

    async def _run_chunk(
        self, backend: str, request: Request, chunk: Chunk, configuration_id: str, audio: Audio
    ) -> None:
        outcome: ChunkResult | Exception
        try:
            outcome = await self._pool.run(configuration_id, audio, request.language, request.prompt)
        except Exception as error:
            outcome = error
        del audio
        # No chunk starts before each change of this end is done: a dispatch then sees the final state.
        self._dispatching = True
        try:
            self._chunk_ended(backend, request, chunk, configuration_id, outcome)
        finally:
            self._dispatching = False
        self._dispatch()

    def _chunk_ended(
        self, backend: str, request: Request, chunk: Chunk, configuration_id: str, outcome: ChunkResult | Exception
    ) -> None:
        self._scheduler.end(backend, request)
        if isinstance(outcome, ChunkResult):
            if request.active:
                request.results.append((chunk, outcome))
                if configuration_id not in request.configurations:
                    request.configurations.append(configuration_id)
                if not request.pending and request.running == 0:
                    self._complete(request)
        else:
            if isinstance(outcome, ChunkFailedError):
                self._fail(request, RequestChunkFailedError(outcome))
                if outcome.reason is FailureReason.LOAD_FAILED:
                    self._fail_waiting_for(outcome)
            else:
                self._fail(request, outcome)

    def _fail_waiting_for(self, failure: ChunkFailedError) -> None:
        """Fail each ready request whose chunks that did not start can use only the worker of the failure."""
        configuration_id = failure.configuration_id
        for request in self._requests.requests:
            if request.ready and request.pending and set(request.selection.workers.values()) == {configuration_id}:
                error = ChunkFailedError(configuration_id, FailureReason.LOAD_FAILED, failure.detail, 0)
                self._fail(request, RequestChunkFailedError(error))

    def _complete(self, request: Request) -> None:
        try:
            transcript = self._merger.merge(request.results)
            if request.prompt and any(not self._pool.capabilities(item).prompt for item in request.configurations):
                warning = MergeWarning(PROMPT_IGNORED, "a configuration of the request does not support the prompt")
                transcript = dataclasses.replace(transcript, warnings=(*transcript.warnings, warning))
        except Exception as error:
            self._fail(request, error)
            return
        request.transcript = transcript
        request.state = RequestState.DONE
        self._end(request)

    def _fail(self, request: Request, error: Exception) -> None:
        if not request.active:
            return
        request.error = error
        request.state = RequestState.FAILED
        self._end(request)

    def cancel(self, request: Request) -> None:
        """Cancel the request. A request that is not in the request list does not change."""
        if not request.active:
            return
        request.cancelled = True
        phase = request.phase
        if phase is Phase.DECODING:
            # A task that did not start does not run its finally block: remove it here.
            task = self._prepare_tasks.pop(request, None)
            if task is not None:
                # The decoder stops ffmpeg and deletes its files.
                task.cancel()
        self._end(request, close_audio=phase is not Phase.SPLITTING)

    def _end(self, request: Request, close_audio: bool = True) -> None:
        """Remove the request from the request list. Close its audio, except during the split."""
        request.phase = Phase.ENDED
        request.pending.clear()
        if close_audio:
            request.close_audio()
        self._requests.remove(request)
        self._scheduler.request_ended(request)
        request.ended.set()
        self._dispatch()

    def _arm_grace_timer(self) -> None:
        """Start a task that runs the scheduler again at the end of the grace time."""
        remaining = self._scheduler.grace_remaining()
        if remaining <= 0 or self._closed:
            return
        if self._grace_timer is not None and not self._grace_timer.done():
            return
        self._grace_timer = self._task(asyncio.create_task(self._grace_wait(remaining)))

    async def _grace_wait(self, seconds: float) -> None:
        await self._clock.sleep(seconds)
        self._grace_timer = None
        self._dispatch()

    def close(self) -> None:
        self._closed = True
        for request in self._requests.requests:
            self.cancel(request)
        if self._grace_timer is not None:
            self._grace_timer.cancel()
            self._grace_timer = None
