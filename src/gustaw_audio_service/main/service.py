"""The transcription of one request from its acceptance to its result (DESIGN, sections 6.1.3 and 6.2.6).

submit selects the configuration and adds the request to the request list. A task of the
request decodes and splits the audio. The chunk scheduler then gives each free slot a chunk.
Each chunk runs on the workers of its request in a task, one chunk of a request at a time.
After the last chunk result, the merger gives the transcript.
The decoded audio is closed when the request ends: done, failed or cancelled.
"""
from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Mapping, Sequence

from gustaw_audio_service.config import Config, ConfigItem, ModelSource
from gustaw_audio_service.main.chunk_results import RepetitionRule, combine_results, remove_repetitions
from gustaw_audio_service.main.chunks import Chunk
from gustaw_audio_service.main.clock import Clock, LoopClock
from gustaw_audio_service.main.decoder import AudioLimitError, DecodedAudio, DecodeError, Decoder
from gustaw_audio_service.main.errors import (
    DecodeFailedError,
    RequestCancelledError,
    RequestChunkFailedError,
    RequestMemoryError,
)
from gustaw_audio_service.main.merger import Merger, MergeWarning, Transcript
from gustaw_audio_service.main.requests import SAMPLE_BYTES, Phase, Request, RequestList
from gustaw_audio_service.main.scheduler import ChunkScheduler
from gustaw_audio_service.main.selection import Catalog, Selection, select
from gustaw_audio_service.main.preprocess import EMPTY_RESULT, TimeMap, chunk_speech, join, shift
from gustaw_audio_service.main.splitter import Split, Splitter, seconds_to_samples
from gustaw_audio_service.main.transcription import (
    RequestHandle,
    RequestState,
    TranscriptionForm,
    TranscriptionService,
)
from gustaw_audio_service.main.vad import Speech, VoiceActivityDetector, find_speech
from gustaw_audio_service.main.worker_pool import WorkerPool
from gustaw_audio_service.shared import BACKENDS, Audio, ChunkFailedError, ChunkResult, FailureReason, audio_duration

# The code of the warning for a prompt that a worker of the request does not support.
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
        return tuple(worker.configuration_id for worker in self._request.selection.workers)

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

    configurations are the configurations, models the models and aliases the aliases of the
    configuration file. Each worker configuration must have a worker of the pool, else
    ValueError. grace_s is PRIORITY_GRACE. repetition holds REPEAT_WORDS and REPEAT_MAX, and
    guard_gap_s is GUARD_GAP. vad is the voice activity detector of the preprocessing for audio
    that the splitter did not run through its detector, and margin_s is PREPROCESS_MARGIN.
    """

    def __init__(
        self,
        configurations: Mapping[str, ConfigItem],
        models: Mapping[str, ModelSource],
        aliases: Mapping[str, str],
        requests: RequestList,
        grace_s: float,
        decoder: Decoder,
        splitter: Splitter,
        merger: Merger,
        pool: WorkerPool,
        repetition: RepetitionRule,
        guard_gap_s: float,
        vad: VoiceActivityDetector,
        margin_s: float,
        clock: Clock | None = None,
    ) -> None:
        self._vad = vad
        self._margin = seconds_to_samples(margin_s)
        self._repetition = repetition
        self._guard_gap_s = guard_gap_s
        self._catalog = Catalog.build(configurations, models, aliases, pool)
        self._requests = requests
        self._clock = clock if clock is not None else LoopClock()
        self._scheduler = ChunkScheduler(requests, grace_s, self._clock)
        self._decoder = decoder
        self._splitter = splitter
        self._merger = merger
        self._pool = pool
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
        vad: VoiceActivityDetector,
        clock: Clock | None = None,
    ) -> ScheduledTranscriptionService:
        """Make the service with the values of the configuration file."""
        return cls(
            configurations=config.configurations,
            models=config.models,
            aliases=config.aliases,
            requests=RequestList(
                config.requests.limit,
                config.requests.non_priority_limit,
                config.requests.retry_after_s,
                config.requests.max_memory_bytes,
                config.requests.priority_reserve_bytes,
            ),
            grace_s=config.scheduler.priority_grace_s,
            decoder=decoder,
            splitter=splitter,
            merger=merger,
            pool=pool,
            repetition=RepetitionRule(config.repetition.words, config.repetition.max),
            guard_gap_s=config.combine.guard_gap_s,
            vad=vad,
            margin_s=config.preprocess.margin_s,
            clock=clock,
        )

    @property
    def requests(self) -> RequestList:
        """Return the request list."""
        return self._requests

    @property
    def scheduler(self) -> ChunkScheduler:
        return self._scheduler

    @property
    def catalog(self) -> Catalog:
        """Return the configurations and the workers of the selection."""
        return self._catalog

    def _task(self, task: asyncio.Task[None]) -> asyncio.Task[None]:
        """Hold a reference to the task until it ends."""
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def submit(self, upload: bytes, form: TranscriptionForm) -> RequestHandle:
        if self._closed:
            raise RuntimeError("the service is closed")
        selection = select(self._catalog, form.model, form.language, form.priority)
        request = self._requests.add(selection, form.language, form.prompt, len(upload), form.audio_preprocessing)
        self._prepare_tasks[request] = self._task(asyncio.create_task(self._prepare(request, upload)))
        return _Handle(self, request)

    async def _prepare(self, request: Request, upload: bytes) -> None:
        """Decode and split the audio of the request, and find the speech parts of each chunk for the preprocessing.

        The request is then ready for the scheduler.
        """
        try:
            # During the decode, the request holds its upload and the decoded audio.
            free = self._requests.free_bytes(request)
            max_samples = None if free is None else max(0, free - request.upload_bytes) // SAMPLE_BYTES
            try:
                audio = await self._decoder.decode(upload, max_samples)
            except DecodeError as error:
                self._fail(request, DecodeFailedError(error.detail))
                return
            except AudioLimitError as error:
                self._fail(request, RequestMemoryError(error.max_samples * SAMPLE_BYTES))
                return
            except Exception as error:
                self._fail(request, error)
                return
            del upload
            request.upload_bytes = 0
            # Another request can have decoded its audio during this decode: check the limit again.
            free = self._requests.free_bytes(request)
            if free is not None and audio.sample_count * SAMPLE_BYTES > free:
                audio.close()
                self._fail(request, RequestMemoryError(free))
                return
            request.audio = audio
            if not request.active:
                request.close_audio()
                return
            request.phase = Phase.SPLITTING
            try:
                split = await self._splitter.split(audio, request.selection.max_chunk_s)
                if request.active and request.audio_preprocessing:
                    request.speech = await self._find_speech(audio, split)
            except Exception as error:
                if not request.active:
                    request.close_audio()
                self._fail(request, error)
                return
            if not request.active:
                # cancel does not close the audio during the split: close it now.
                request.close_audio()
                return
            if not split.chunks:
                self._fail(request, ValueError("the splitter gave no chunks"))
                return
            request.set_chunks(split.chunks)
            self._skip_silent(request)
        finally:
            self._prepare_tasks.pop(request, None)
        self._dispatch()

    async def _find_speech(self, audio: DecodedAudio, split: Split) -> dict[int, tuple[Speech, ...]]:
        """Return the speech parts of each chunk with PREPROCESS_MARGIN, in samples from the start of the chunk.

        The probabilities of the splitter give them. Without them, the detector runs on each
        chunk, in a thread.
        """
        if split.probabilities is not None:
            speech = find_speech(split.probabilities, audio.sample_count)
            return {chunk.index: chunk_speech(speech, chunk, self._margin) for chunk in split.chunks}
        parts: dict[int, tuple[Speech, ...]] = {}
        for chunk in split.chunks:
            probabilities = await asyncio.to_thread(self._vad.speech_probabilities, audio.read(chunk))
            speech = shift(find_speech(probabilities, chunk.samples), chunk.start)
            parts[chunk.index] = chunk_speech(speech, chunk, self._margin)
        return parts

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
                for backend in BACKENDS:
                    request = self._scheduler.next_request(backend)
                    if request is not None:
                        self._start_chunk(request)
        finally:
            self._dispatching = False
        self._arm_grace_timer()

    def _skip_silent(self, request: Request) -> None:
        """Give each next chunk with no speech part an empty chunk result: no worker runs it.

        It runs after the split and after each chunk end, so a request whose other chunks have no
        speech completes at once and does not wait for a slot. A request with all chunk results completes.
        """
        if not request.active or request.running:
            return
        while request.pending and request.audio_preprocessing and not request.speech.get(request.pending[0].index):
            request.results.append((request.pending.popleft(), EMPTY_RESULT))
        if not request.pending and request.ready:
            self._complete(request)

    def _start_chunk(self, request: Request) -> None:
        chunk = request.pending.popleft()
        try:
            if request.audio is None:
                raise RuntimeError("the request has no audio")
            audio = request.audio.read(chunk)
        except Exception as error:
            self._fail(request, error)
            return
        self._scheduler.start(request)
        if request.state is RequestState.QUEUED:
            request.state = RequestState.RUNNING
        self._task(asyncio.create_task(self._run_chunk(request, chunk, audio)))

    async def _run_chunk(self, request: Request, chunk: Chunk, audio: Audio) -> None:
        outcome: ChunkResult | Exception
        try:
            outcome = await self._transcribe(request, chunk, audio)
        except Exception as error:
            outcome = error
        del audio
        # No chunk starts before each change of this end is done: a dispatch then sees the final state.
        self._dispatching = True
        try:
            self._chunk_ended(request, chunk, outcome)
        finally:
            self._dispatching = False
        self._dispatch()

    async def _transcribe(self, request: Request, chunk: Chunk, audio: Audio) -> ChunkResult:
        """Return the chunk result of the audio of one chunk (DESIGN, section 6.1.4).

        With the preprocessing, the workers get the joined speech parts of the chunk, and the time
        map changes the times of their results back to times of the chunk. A worker configuration
        runs the chunk on its worker, with the repetition check for a model with no trait
        no_hallucination. A combined configuration runs the chunk on the primary and the guard at
        the same time, and returns when both are done.
        """
        duration_s = audio_duration(audio)
        time_map: TimeMap | None = None
        if request.audio_preprocessing:
            parts = request.speech[chunk.index]
            if parts != (Speech(0, chunk.samples),):
                audio, time_map = join(audio, parts)
        selection = request.selection
        primary, guard = selection.primary, selection.guard
        if guard is None:
            result = await self._pool.run(primary.configuration_id, audio, request.language, request.prompt)
            result = self._mapped(result, time_map)
            return result if primary.no_hallucination else remove_repetitions(result, self._repetition)
        outcomes = await asyncio.gather(
            self._pool.run(primary.configuration_id, audio, request.language, request.prompt),
            self._pool.run(guard.configuration_id, audio, request.language, request.prompt),
            return_exceptions=True,
        )
        primary_result, guard_result = outcomes
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
        if not isinstance(primary_result, ChunkResult) or not isinstance(guard_result, ChunkResult):
            raise TypeError("the worker pool gave no chunk result")
        return combine_results(
            self._mapped(primary_result, time_map),
            self._mapped(guard_result, time_map),
            duration_s,
            self._repetition,
            self._guard_gap_s,
        )

    @staticmethod
    def _mapped(result: ChunkResult, time_map: TimeMap | None) -> ChunkResult:
        """Return the result with the times of the chunk: the time map changes them after the preprocessing."""
        return result if time_map is None else time_map.apply(result)

    def _chunk_ended(self, request: Request, chunk: Chunk, outcome: ChunkResult | Exception) -> None:
        self._scheduler.end(request)
        if isinstance(outcome, ChunkResult):
            if request.active:
                # One chunk of a request runs at a time: the results arrive in the order of the chunks.
                request.results.append((chunk, outcome))
                if request.running == 0:
                    self._skip_silent(request)
        else:
            if isinstance(outcome, ChunkFailedError):
                self._fail(request, RequestChunkFailedError(outcome))
                if outcome.reason is FailureReason.LOAD_FAILED:
                    self._fail_waiting_for(outcome)
            else:
                self._fail(request, outcome)

    def _fail_waiting_for(self, failure: ChunkFailedError) -> None:
        """Fail each ready request with the worker of the failure."""
        configuration_id = failure.configuration_id
        for request in self._requests.requests:
            workers = request.selection.workers
            if request.ready and any(worker.configuration_id == configuration_id for worker in workers):
                error = ChunkFailedError(configuration_id, FailureReason.LOAD_FAILED, failure.detail, 0)
                self._fail(request, RequestChunkFailedError(error))

    def _complete(self, request: Request) -> None:
        try:
            transcript = self._merger.merge(request.results)
            # The text comes from the primary. A guard without the prompt capability does not change it.
            if request.prompt and not request.selection.primary.capabilities.prompt:
                warning = MergeWarning(PROMPT_IGNORED, "the worker of the request does not support the prompt")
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
