"""Tests of the request list, the chunk scheduler and the transcription of a request (DESIGN, section 6.1.3).

The tests use the fake worker pool of fake_worker_pool.py, and the fake decoder, splitter and
clock of fake_pipeline.py. The configurations are the default set of DESIGN of test_selection.py:
four workers and the aliases. A request of a test is a normal request, unless the test asks for
priority. A chunk ends only when the test ends it.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

import pytest

import fake_pipeline
from fake_pipeline import FakeClock, FakeDecoder, FakeSplitter, chunk_tag, upload
from fake_vad import FakeVad
from fake_worker_pool import FakeCall, FakeWorkerPool
from gustaw_audio_service.main.errors import (
    DecodeFailedError,
    InvalidValueError,
    ModelNotFoundError,
    RequestCancelledError,
    RequestChunkFailedError,
    RequestMemoryError,
    RequestListFullError,
)
from gustaw_audio_service.main.chunk_results import RepetitionRule
from gustaw_audio_service.main.vad import FRAME_SAMPLES, Probabilities
from gustaw_audio_service.main.merger import OverlapMerger
from gustaw_audio_service.main.requests import SAMPLE_BYTES, RequestList
from gustaw_audio_service.main.service import PROMPT_IGNORED, ScheduledTranscriptionService
from gustaw_audio_service.main.transcription import RequestHandle, RequestState, TranscriptionForm
from gustaw_audio_service.shared import SAMPLE_RATE, Audio, Capabilities, ChunkFailedError, ChunkResult, FailureReason, Segment, Word
from test_selection import (
    ALIASES,
    COMBO,
    CONFIGURATIONS,
    A2_GPU,
    MODELS,
    B_GPU,
    B_NPU,
    A_GPU,
    WORKER_CAPABILITIES,
    WORKER_LANGUAGES,
    WORKERS,
)

GRACE_S: float = 60.0
# REPEAT_WORDS and REPEAT_MAX of the tests: the defaults of DESIGN.
REPETITION: RepetitionRule = RepetitionRule(6, 3)
# GUARD_GAP of the tests, in seconds: less than the length of one chunk of the fake decoder (10 ms).
GUARD_GAP_S: float = 0.004
# PREPROCESS_MARGIN of the tests: the default of DESIGN.
MARGIN_S: float = 0.2
# The time limit of each test: a request that does not end fails the test and does not stop the run.
TEST_TIMEOUT_S: float = 10.0


class Harness:
    """The service with the fakes, in the event loop of one test."""

    def __init__(
        self,
        folder: Path,
        capabilities: Mapping[str, Capabilities] | None = None,
        limit: int = 8,
        non_priority_limit: int = 4,
        languages: Mapping[str, frozenset[str] | None] | None = None,
        max_memory_bytes: int | None = None,
        priority_reserve_bytes: int = 0,
        chunk_samples: int = fake_pipeline.CHUNK_SAMPLES,
        vad: FakeVad | None = None,
        splitter_vad: FakeVad | None = None,
        splitter_probabilities: bool = True,
        margin_s: float = MARGIN_S,
    ) -> None:
        self.folder = folder
        self.pool = FakeWorkerPool(capabilities or WORKER_CAPABILITIES, languages={**WORKER_LANGUAGES, **(languages or {})})
        self.decoder = FakeDecoder(folder, chunk_samples)
        # By default, the fake splitter gives the probabilities: the preprocessing runs no thread.
        if splitter_probabilities:
            self.splitter = FakeSplitter(chunk_samples, splitter_vad if splitter_vad is not None else FakeVad())
        else:
            self.splitter = FakeSplitter(chunk_samples)
        # The detector of the preprocessing: by default, each frame is speech.
        self.vad = vad if vad is not None else FakeVad()
        self.clock = FakeClock()
        self.service = ScheduledTranscriptionService(
            configurations=CONFIGURATIONS,
            models=MODELS,
            aliases=ALIASES,
            requests=RequestList(limit, non_priority_limit, 5, max_memory_bytes, priority_reserve_bytes),
            grace_s=GRACE_S,
            decoder=self.decoder,
            splitter=self.splitter,
            merger=OverlapMerger(2),
            pool=self.pool,
            repetition=REPETITION,
            guard_gap_s=GUARD_GAP_S,
            vad=self.vad,
            margin_s=margin_s,
            clock=self.clock,
        )

    async def submit(
        self,
        tag: int,
        chunks: int,
        model: str,
        priority: bool = False,
        language: str | None = None,
        prompt: str | None = None,
        audio_preprocessing: bool = True,
    ) -> RequestHandle:
        form = TranscriptionForm(model, language, prompt, priority, audio_preprocessing)
        handle = await self.service.submit(upload(tag, chunks), form)
        await settle()
        return handle

    def running(self) -> list[tuple[str, float]]:
        """Return the configuration ID and the chunk tag of each chunk that runs."""
        return [(call.configuration_id, call.tag) for call in self.pool.running()]

    def call(self, tag: int, index: int) -> FakeCall:
        value = chunk_tag(tag, index)
        found = [call for call in self.pool.running() if call.tag == value]
        assert len(found) == 1, f"chunk {value} does not run: {self.running()}"
        return found[0]

    async def complete(self, tag: int, index: int) -> None:
        self.pool.complete(self.call(tag, index))
        await settle()

    def call_on(self, configuration_id: str, tag: int, index: int) -> FakeCall:
        """Return the running call of the chunk on the worker: a chunk of a combined request runs on two workers."""
        value = chunk_tag(tag, index)
        found = [call for call in self.pool.running() if call.tag == value and call.configuration_id == configuration_id]
        assert len(found) == 1, f"chunk {value} does not run on {configuration_id}: {self.running()}"
        return found[0]

    async def complete_on(self, configuration_id: str, tag: int, index: int, result: ChunkResult | None = None) -> None:
        self.pool.complete(self.call_on(configuration_id, tag, index), result)
        await settle()

    async def advance(self, seconds: float) -> None:
        self.clock.advance(seconds)
        await settle()

    def files(self) -> list[Path]:
        return sorted(self.folder.iterdir()) if self.folder.exists() else []

    def started(self) -> list[float]:
        """Return the chunk tag of each chunk that started, in the order of the start."""
        return [call.tag for call in self.pool.calls]


async def settle() -> None:
    """Let each task of the event loop run until it waits for a fake."""
    for _ in range(50):
        await asyncio.sleep(0)


def _run(tmp_path: Path, body: Callable[[Harness], Awaitable[None]], non_priority_limit: int = 4) -> None:
    async def main() -> None:
        harness = Harness(tmp_path / "audio", non_priority_limit=non_priority_limit)
        await body(harness)
        assert harness.files() == [], "a temporary audio file stays"

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


def _failure(reason: FailureReason, configuration_id: str = A2_GPU) -> ChunkFailedError:
    return ChunkFailedError(configuration_id, reason, "fake failure", 2)


def test_selection_errors_raise_at_once_and_add_no_request(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        with pytest.raises(ModelNotFoundError):
            await harness.submit(1, 1, "a-tiny")
        with pytest.raises(ModelNotFoundError):
            await harness.submit(1, 1, "auto")
        with pytest.raises(InvalidValueError):
            await harness.submit(1, 1, "")
        with pytest.raises(InvalidValueError):
            await harness.submit(1, 1, "b", language="ja")
        assert len(harness.service.requests) == 0
        assert harness.decoder.decoded == []

    _run(tmp_path, body)


def test_request_list_limits(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        handles = []
        for tag in range(1, 5):
            harness.decoder.gates.close(tag)
            handles.append(await harness.submit(tag, 1, B_NPU if tag == 4 else A2_GPU))
        # Four requests that are not priority requests decode: the fifth one is over the limit.
        with pytest.raises(RequestListFullError) as full:
            await harness.submit(5, 1, A2_GPU)
        assert (full.value.status, full.value.error_type, full.value.code) == (429, "rate_limit_error", "request_list_full")
        assert full.value.retry_after_s == 5
        for tag in range(5, 9):
            harness.decoder.gates.close(tag)
            handles.append(await harness.submit(tag, 1, A_GPU, priority=True))
        with pytest.raises(RequestListFullError):
            await harness.submit(9, 1, A_GPU, priority=True)
        assert len(harness.service.requests) == 8
        handles[0].cancel()
        harness.decoder.gates.close(10)
        handles.append(await harness.submit(10, 1, A2_GPU))
        assert len(harness.service.requests) == 8
        harness.service.close()
        await settle()

    _run(tmp_path, body)


def test_priority_request_excludes_other_requests_also_during_its_decode(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        normal = await harness.submit(1, 2, A2_GPU)
        npu = await harness.submit(2, 2, B_NPU)
        assert harness.running() == [(A2_GPU, 100), (B_NPU, 200)]
        harness.decoder.gates.close(3)
        priority = await harness.submit(3, 1, A_GPU, priority=True)
        # A running chunk is not stopped. After it, no chunk of another request starts on either slot.
        await harness.complete(1, 0)
        await harness.complete(2, 0)
        assert harness.running() == []
        harness.decoder.gates.open(3)
        await settle()
        # The worker of the priority request is on the GPU: the NPU stays free.
        assert harness.running() == [(A_GPU, 300)]
        await harness.complete(3, 0)
        assert (await priority.result()).text == "c300"
        # The NPU stays in use in the grace time.
        assert harness.running() == [(B_NPU, 201)]
        await harness.complete(2, 1)
        await npu.result()
        await harness.advance(GRACE_S)
        await harness.complete(1, 1)
        await normal.result()

    _run(tmp_path, body)


def test_priority_requests_run_in_arrival_order_one_chunk_at_a_time_and_lock_each_slot(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        first = await harness.submit(1, 2, B_NPU, priority=True)
        second = await harness.submit(2, 1, "b", priority=True)
        normal = await harness.submit(3, 1, A2_GPU)
        # The first priority request runs on the NPU. The GPU stays free for the other requests.
        assert harness.running() == [(B_NPU, 100)]
        await harness.complete(1, 0)
        assert harness.running() == [(B_NPU, 101)]
        await harness.complete(1, 1)
        result = await first.result()
        assert [segment.text for segment in result.segments] == ["c100", "c101"]
        assert tuple(first.configurations) == (B_NPU,)
        # The second priority request then gets its worker on the GPU.
        assert harness.running() == [(B_GPU, 200)]
        await harness.complete(2, 0)
        await second.result()
        # The grace time blocks the GPU for the normal request.
        assert harness.running() == []
        await harness.advance(GRACE_S)
        assert harness.running() == [(A2_GPU, 300)]
        await harness.complete(3, 0)
        await normal.result()
        assert harness.started() == [100, 101, 200, 300]

    _run(tmp_path, body)


def test_a_running_chunk_of_a_priority_request_locks_each_slot_also_after_its_end(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        priority = await harness.submit(1, 2, B_NPU, priority=True)
        normal = await harness.submit(2, 1, A2_GPU)
        assert harness.running() == [(B_NPU, 100)]
        priority.cancel()
        await settle()
        # The request ended, but its chunk still runs: the GPU stays locked.
        assert harness.running() == [(B_NPU, 100)]
        await harness.complete(1, 0)
        # The end of the chunk starts the grace time.
        assert harness.service.scheduler.grace_remaining() == GRACE_S
        assert harness.running() == []
        await harness.advance(GRACE_S)
        assert harness.running() == [(A2_GPU, 200)]
        await harness.complete(2, 0)
        await normal.result()
        with pytest.raises(RequestCancelledError):
            await priority.result()

    _run(tmp_path, body)


def test_a_request_runs_each_chunk_on_its_worker_in_the_order_of_the_audio(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        handle = await harness.submit(1, 3, B_NPU)
        # The GPU is free, but the request uses only its worker on the NPU, one chunk at a time.
        for index in range(3):
            assert harness.running() == [(B_NPU, 100 + index)]
            await harness.complete(1, index)
        result = await handle.result()
        assert result.text == "c100 c101 c102"
        assert tuple(handle.configurations) == (B_NPU,)
        assert harness.splitter.calls == [(1, 20)]

    _run(tmp_path, body)


@pytest.mark.parametrize("ending", ["done", "failed", "cancelled"])
def test_grace_starts_at_the_end_of_the_last_chunk_and_blocks_only_the_gpu(tmp_path: Path, ending: str) -> None:
    async def body(harness: Harness) -> None:
        priority = await harness.submit(1, 1, A_GPU, priority=True)
        normal = await harness.submit(2, 1, A2_GPU)
        npu = await harness.submit(3, 1, B_NPU)
        assert harness.running() == [(A_GPU, 100)]
        if ending == "cancelled":
            priority.cancel()
            await settle()
        await harness.advance(30)
        # The grace time did not start: the chunk of the priority request still runs.
        if ending == "failed":
            harness.pool.fail(harness.call(1, 0), _failure(FailureReason.ERROR, A_GPU))
            await settle()
        else:
            await harness.complete(1, 0)
        # The NPU takes the normal request at once; the GPU waits for the grace time.
        assert harness.running() == [(B_NPU, 300)]
        await harness.complete(3, 0)
        await npu.result()
        await harness.advance(GRACE_S - 1)
        assert harness.running() == []
        await harness.advance(1)
        assert harness.running() == [(A2_GPU, 200)]
        await harness.complete(2, 0)
        await normal.result()
        if ending == "done":
            await priority.result()
        elif ending == "failed":
            with pytest.raises(RequestChunkFailedError):
                await priority.result()
        else:
            with pytest.raises(RequestCancelledError):
                await priority.result()

    _run(tmp_path, body)


@pytest.mark.parametrize("ending", ["decode_failed", "split_failed", "cancelled"])
def test_a_priority_request_with_no_chunk_that_ran_starts_no_grace(tmp_path: Path, ending: str) -> None:
    async def body(harness: Harness) -> None:
        if ending == "split_failed":
            harness.splitter.gates.close(1)
            harness.splitter.fail_tags.add(1)
        else:
            harness.decoder.gates.close(1)
            if ending == "decode_failed":
                harness.decoder.fail_tags.add(1)
        priority = await harness.submit(1, 1, A_GPU, priority=True)
        normal = await harness.submit(2, 1, A2_GPU)
        # The priority request is in work: the normal request waits.
        assert harness.running() == []
        if ending == "cancelled":
            priority.cancel()
        elif ending == "split_failed":
            harness.splitter.gates.open(1)
        else:
            harness.decoder.gates.open(1)
        await settle()
        # No chunk of the priority request ran: no grace time, and the normal request gets the GPU at once.
        assert harness.service.scheduler.grace_remaining() == 0
        assert harness.running() == [(A2_GPU, 200)]
        await harness.complete(2, 0)
        await normal.result()
        if ending == "cancelled":
            with pytest.raises(RequestCancelledError):
                await priority.result()
        elif ending == "decode_failed":
            with pytest.raises(DecodeFailedError):
                await priority.result()
        else:
            with pytest.raises(RuntimeError):
                await priority.result()
        assert harness.started() == [200]

    _run(tmp_path, body)


@pytest.mark.parametrize("ending", ["failed", "cancelled"])
def test_a_priority_request_that_ends_after_a_chunk_ran_starts_the_grace(tmp_path: Path, ending: str) -> None:
    async def body(harness: Harness) -> None:
        priority = await harness.submit(1, 2, A_GPU, priority=True)
        normal = await harness.submit(2, 1, A2_GPU)
        await harness.complete(1, 0)
        assert harness.running() == [(A_GPU, 101)]
        if ending == "failed":
            harness.pool.fail(harness.call(1, 1), _failure(FailureReason.ERROR, A_GPU))
            await settle()
        else:
            priority.cancel()
            await settle()
            # The chunk that runs still blocks the GPU.
            assert harness.running() == [(A_GPU, 101)]
            await harness.complete(1, 1)
        # The grace time starts at the end of the last chunk.
        assert harness.service.scheduler.grace_remaining() == GRACE_S
        assert harness.running() == []
        await harness.advance(GRACE_S - 1)
        assert harness.running() == []
        await harness.advance(1)
        assert harness.running() == [(A2_GPU, 200)]
        await harness.complete(2, 0)
        await normal.result()
        expected: type[Exception] = RequestChunkFailedError if ending == "failed" else RequestCancelledError
        with pytest.raises(expected):
            await priority.result()

    _run(tmp_path, body)


def test_normal_requests_run_by_readiness_and_keep_the_gpu(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        harness.decoder.gates.close(1)
        older = await harness.submit(1, 1, A2_GPU)
        newer = await harness.submit(2, 2, A2_GPU)
        # The scheduler skips the older request: it is not ready.
        assert harness.running() == [(A2_GPU, 200)]
        harness.decoder.gates.open(1)
        await settle()
        # The newer request started: it keeps the GPU until it is complete.
        await harness.complete(2, 0)
        assert harness.running() == [(A2_GPU, 201)]
        await harness.complete(2, 1)
        assert harness.running() == [(A2_GPU, 100)]
        await harness.complete(1, 0)
        await older.result()
        await newer.result()
        assert harness.started() == [200, 201, 100]

    _run(tmp_path, body)


def test_a_normal_request_keeps_the_npu_and_runs_beside_a_normal_request_on_the_gpu(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        harness.decoder.gates.close(1)
        older = await harness.submit(1, 1, B_NPU)
        newer = await harness.submit(2, 2, B_NPU)
        gpu = await harness.submit(3, 1, A2_GPU)
        assert set(harness.running()) == {(A2_GPU, 300), (B_NPU, 200)}
        harness.decoder.gates.open(1)
        await settle()
        await harness.complete(2, 0)
        assert set(harness.running()) == {(A2_GPU, 300), (B_NPU, 201)}
        await harness.complete(2, 1)
        assert set(harness.running()) == {(A2_GPU, 300), (B_NPU, 100)}
        await harness.complete(1, 0)
        await harness.complete(3, 0)
        for handle in (older, newer, gpu):
            await handle.result()

    _run(tmp_path, body)


def test_cancel_of_a_request_with_a_running_chunk(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        first = await harness.submit(1, 3, A2_GPU)
        assert harness.running() == [(A2_GPU, 100)]
        audio = harness.decoder.decoded[0]
        first.cancel()
        # The request leaves the request list at once, and its audio is deleted.
        assert first.cancelled
        assert len(harness.service.requests) == 0
        assert audio.closed and not audio.path.exists()
        second = await harness.submit(2, 1, A2_GPU)
        # The running chunk is not stopped: the slot stays busy until it ends.
        assert harness.running() == [(A2_GPU, 100)]
        await harness.complete(1, 0)
        assert harness.running() == [(A2_GPU, 200)]
        await harness.complete(2, 0)
        await second.result()
        with pytest.raises(RequestCancelledError):
            await first.result()
        # The result of the running chunk is ignored, and the other chunks did not run.
        assert first.chunks_done == 0
        assert harness.started() == [100, 200]

    _run(tmp_path, body, non_priority_limit=1)


def test_cancel_during_the_decode_and_during_the_split(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        harness.decoder.gates.close(1)
        decoding = await harness.submit(1, 1, A2_GPU)
        decoding.cancel()
        await settle()
        assert harness.decoder.cancelled == [1]
        with pytest.raises(RequestCancelledError):
            await decoding.result()
        harness.splitter.gates.close(2)
        splitting = await harness.submit(2, 1, A2_GPU)
        splitting.cancel()
        await settle()
        # The audio stays until the split returns.
        assert len(harness.files()) == 1
        harness.splitter.gates.open(2)
        await settle()
        assert harness.splitter.closed_during_split == 0
        assert harness.files() == []
        assert harness.pool.calls == []
        with pytest.raises(RequestCancelledError):
            await splitting.result()
        # A split that fails after the cancellation also closes the audio.
        harness.splitter.gates.close(3)
        harness.splitter.fail_tags.add(3)
        failing = await harness.submit(3, 1, A2_GPU)
        failing.cancel()
        harness.splitter.gates.open(3)
        await settle()
        assert harness.files() == []
        with pytest.raises(RequestCancelledError):
            await failing.result()

    _run(tmp_path, body)


def test_close_cancels_each_request_and_rejects_a_later_submit(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        running = await harness.submit(1, 2, A2_GPU)
        harness.decoder.gates.close(2)
        decoding = await harness.submit(2, 1, A2_GPU)
        # The task of this request does not start before close.
        not_started = await harness.service.submit(upload(3, 1), TranscriptionForm(A_GPU, priority=True))
        harness.service.close()
        await settle()
        assert len(harness.service.requests) == 0
        assert harness.decoder.cancelled == [2]
        assert [audio.closed for audio in harness.decoder.decoded] == [True]
        assert harness.service._prepare_tasks == {}
        with pytest.raises(RuntimeError):
            await harness.service.submit(upload(4, 1), TranscriptionForm(A2_GPU, priority=False))
        # The running chunk is not stopped. Its end starts no other chunk.
        await harness.complete(1, 0)
        assert harness.running() == []
        assert harness.started() == [100]
        for handle in (running, decoding, not_started):
            assert handle.cancelled
            with pytest.raises(RequestCancelledError):
                await handle.result()

    _run(tmp_path, body)


def test_a_failed_chunk_fails_the_request_and_other_requests_continue(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        failing = await harness.submit(1, 3, A2_GPU)
        npu = await harness.submit(2, 2, B_NPU)
        other = await harness.submit(3, 1, A2_GPU)
        harness.pool.fail(harness.call(1, 0), _failure(FailureReason.ERROR))
        await settle()
        assert failing.status is RequestState.FAILED
        with pytest.raises(RequestChunkFailedError) as caught:
            await failing.result()
        assert (caught.value.status, caught.value.error_type, caught.value.code) == (500, "server_error", "chunk_failed")
        assert caught.value.cause.reason is FailureReason.ERROR
        assert failing.error is caught.value
        # The other chunks of the failed request do not run. The other requests continue.
        assert set(harness.running()) == {(A2_GPU, 300), (B_NPU, 200)}
        await harness.complete(3, 0)
        await harness.complete(2, 0)
        await harness.complete(2, 1)
        await other.result()
        await npu.result()
        assert 101 not in harness.started()

    _run(tmp_path, body)


def test_load_failed_fails_the_waiting_requests_of_that_worker(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        failing = await harness.submit(1, 2, A2_GPU)
        waiting = await harness.submit(2, 1, A2_GPU)
        other_worker = await harness.submit(3, 1, A_GPU)
        harness.decoder.gates.close(4)
        decoding = await harness.submit(4, 1, A2_GPU)
        harness.pool.fail(harness.call(1, 0), ChunkFailedError(A2_GPU, FailureReason.LOAD_FAILED, "no model", 1))
        await settle()
        with pytest.raises(RequestChunkFailedError):
            await failing.result()
        with pytest.raises(RequestChunkFailedError) as caught:
            await waiting.result()
        assert caught.value.cause.reason is FailureReason.LOAD_FAILED
        assert caught.value.cause.attempts == 0
        # A request on another worker and a request that decodes do not fail.
        assert harness.running() == [(A_GPU, 300)]
        harness.decoder.gates.open(4)
        await settle()
        await harness.complete(3, 0)
        await other_worker.result()
        assert harness.running() == [(A2_GPU, 400)]
        await harness.complete(4, 0)
        await decoding.result()

    _run(tmp_path, body)


def test_progress_state_language_and_result(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        harness.decoder.gates.close(1)
        handle = await harness.submit(1, 3, A2_GPU, language="pl", prompt="Gustaw")
        assert (handle.status, handle.chunks_done, handle.chunks_total) == (RequestState.QUEUED, 0, None)
        harness.decoder.gates.open(1)
        await settle()
        assert (handle.status, handle.chunks_done, handle.chunks_total) == (RequestState.RUNNING, 0, 3)
        assert harness.splitter.calls == [(1, 30)]
        for index in range(3):
            call = harness.call(1, index)
            assert (call.language, call.prompt) == ("pl", "Gustaw")
            await harness.complete(1, index)
            assert handle.chunks_done == index + 1
        assert handle.status is RequestState.DONE
        result = await handle.result()
        assert (result.text, result.language, result.warnings) == ("c100 c101 c102", "pl", ())
        assert result.duration_s == pytest.approx(3 * fake_pipeline.CHUNK_SAMPLES / 16000)
        assert tuple(handle.configurations) == (A2_GPU,)
        assert handle.selection.model_id == A2_GPU
        assert len(harness.service.requests) == 0

    _run(tmp_path, body)


def test_a_prompt_without_the_capability_gives_a_warning(tmp_path: Path) -> None:
    no_prompt = Capabilities(language_detection=True, prompt=False, word_times=True)
    capabilities = {item: (no_prompt if item == A2_GPU else WORKER_CAPABILITIES[item]) for item in WORKERS}

    async def body(harness: Harness) -> None:
        results = []
        cases: tuple[tuple[int, str, str | None], ...] = (
            (1, A2_GPU, "word"),
            (2, A2_GPU, None),
            (3, A_GPU, "word"),
            (4, B_GPU, "word"),
        )
        for tag, model, prompt in cases:
            handle = await harness.submit(tag, 1, model, prompt=prompt)
            await harness.complete(tag, 0)
            results.append(await handle.result())
        assert [warning.code for warning in results[0].warnings] == [PROMPT_IGNORED]
        assert results[1].warnings == ()
        assert results[2].warnings == ()
        assert [warning.code for warning in results[3].warnings] == [PROMPT_IGNORED]

    async def main() -> None:
        harness = Harness(tmp_path / "audio", capabilities=capabilities)
        await body(harness)

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


# The decoded audio of one chunk of the fake decoder: CHUNK_SAMPLES float32 samples.
CHUNK_BYTES: int = fake_pipeline.CHUNK_SAMPLES * SAMPLE_BYTES
# The size of upload(tag, chunks) with a tag and a number of chunks of one digit.
UPLOAD_BYTES: int = len(upload(1, 1))
# The memory above the chunks of a limit: a request of one chunk then fits with its upload.
SLACK_BYTES: int = 8


def _memory_harness(tmp_path: Path, total_bytes: int, reserve_bytes: int) -> Harness:
    return Harness(tmp_path / "audio", max_memory_bytes=total_bytes, priority_reserve_bytes=reserve_bytes)


def _max_samples(free_bytes: int) -> int:
    """Return the maximum of a decode with free_bytes of free memory: the upload uses a part of it."""
    return (free_bytes - UPLOAD_BYTES) // SAMPLE_BYTES


def test_the_memory_of_the_request_list_has_a_limit_with_a_reserve_for_priority(tmp_path: Path) -> None:
    async def main() -> None:
        harness = _memory_harness(tmp_path, 5 * CHUNK_BYTES + SLACK_BYTES, 2 * CHUNK_BYTES)
        first = await harness.submit(1, 2, A2_GPU)
        # A request that is not a priority request can use the limit less the reserve.
        assert harness.decoder.max_samples[1] == _max_samples(3 * CHUNK_BYTES + SLACK_BYTES)
        too_large = await harness.submit(2, 2, A2_GPU)
        assert harness.decoder.max_samples[2] == _max_samples(CHUNK_BYTES + SLACK_BYTES)
        with pytest.raises(RequestMemoryError) as caught:
            await too_large.result()
        assert (caught.value.status, caught.value.error_type, caught.value.code) == (
            413,
            "invalid_request_error",
            "request_memory_exceeded",
        )
        assert caught.value.param == "file"
        assert too_large.status is RequestState.FAILED
        fits = await harness.submit(3, 1, A2_GPU)
        assert fits.status is RequestState.QUEUED
        # A priority request can also use the reserve.
        priority_too_large = await harness.submit(4, 3, A_GPU, priority=True)
        assert harness.decoder.max_samples[4] == _max_samples(2 * CHUNK_BYTES + SLACK_BYTES)
        with pytest.raises(RequestMemoryError):
            await priority_too_large.result()
        await harness.submit(5, 2, A_GPU, priority=True)
        assert len(harness.service.requests) == 3
        # The list holds 5 chunks of decoded audio: only the upload of a request fits.
        full = await harness.submit(6, 1, A_GPU, priority=True)
        assert harness.decoder.max_samples[6] == _max_samples(SLACK_BYTES)
        with pytest.raises(RequestMemoryError):
            await full.result()
        # A request that leaves the list frees its memory.
        first.cancel()
        await harness.submit(7, 1, A_GPU, priority=True)
        assert harness.decoder.max_samples[7] == _max_samples(2 * CHUNK_BYTES + SLACK_BYTES)
        harness.service.close()
        await settle()
        assert harness.files() == [], "a temporary audio file stays"

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


def test_an_upload_over_the_free_memory_of_its_class_is_not_accepted(tmp_path: Path) -> None:
    async def main() -> None:
        harness = _memory_harness(tmp_path, 2 * CHUNK_BYTES, CHUNK_BYTES)
        large_upload = b"x" * (CHUNK_BYTES + 1)
        with pytest.raises(RequestMemoryError) as caught:
            await harness.service.submit(large_upload, TranscriptionForm(A2_GPU, priority=False))
        assert caught.value.free_bytes == CHUNK_BYTES
        assert len(harness.service.requests) == 0
        # A priority request can use the reserve for its upload.
        await harness.service.submit(large_upload, TranscriptionForm(A_GPU, priority=True))
        assert len(harness.service.requests) == 1
        harness.service.close()
        await settle()
        assert harness.files() == [], "a temporary audio file stays"

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


def test_a_decode_that_ends_after_another_decode_checks_the_limit_again(tmp_path: Path) -> None:
    async def main() -> None:
        harness = _memory_harness(tmp_path, 3 * CHUNK_BYTES + SLACK_BYTES, 0)
        harness.decoder.gates.close(1)
        harness.decoder.gates.close(2)
        first = await harness.submit(1, 2, A2_GPU)
        second = await harness.submit(2, 2, A2_GPU)
        # Both decodes start before an end. The first one can have all the memory. The second one can
        # have all the memory less the upload of the first one: the first decode still holds it.
        total = 3 * CHUNK_BYTES + SLACK_BYTES
        assert harness.decoder.max_samples == {1: _max_samples(total), 2: _max_samples(total - UPLOAD_BYTES)}
        harness.decoder.gates.open(1)
        await settle()
        harness.decoder.gates.open(2)
        await settle()
        with pytest.raises(RequestMemoryError):
            await second.result()
        assert first.status is not RequestState.FAILED
        assert len(harness.service.requests) == 1
        harness.service.close()
        await settle()
        assert harness.files() == [], "a temporary audio file stays"

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


def test_the_audio_is_closed_after_a_decode_or_split_failure(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        handle = await harness.service.submit(fake_pipeline.BAD, TranscriptionForm(A2_GPU, priority=False))
        await settle()
        with pytest.raises(DecodeFailedError) as caught:
            await handle.result()
        assert (caught.value.status, caught.value.code) == (400, "decode_failed")
        assert handle.status is RequestState.FAILED
        harness.splitter.fail_tags.add(2)
        split = await harness.submit(2, 1, A2_GPU)
        with pytest.raises(RuntimeError):
            await split.result()
        assert split.status is RequestState.FAILED
        assert len(harness.service.requests) == 0

    _run(tmp_path, body)


def test_a_configuration_without_a_worker_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ScheduledTranscriptionService(
            configurations=CONFIGURATIONS,
            models=MODELS,
            aliases=ALIASES,
            requests=RequestList(8, 4, 5),
            grace_s=GRACE_S,
            decoder=FakeDecoder(tmp_path),
            splitter=FakeSplitter(),
            merger=OverlapMerger(2),
            pool=FakeWorkerPool({A_GPU: WORKER_CAPABILITIES[A_GPU]}),
            repetition=REPETITION,
            guard_gap_s=GUARD_GAP_S,
            vad=FakeVad(),
            margin_s=MARGIN_S,
            clock=FakeClock(),
        )


def test_each_worker_of_the_configuration_must_know_the_language(tmp_path: Path) -> None:
    async def main() -> None:
        languages: dict[str, frozenset[str] | None] = {B_NPU: frozenset({"de"}), B_GPU: None}
        harness = Harness(tmp_path / "audio", languages=languages)
        for model, language in ((A_GPU, "xx"), (B_NPU, "pl")):
            with pytest.raises(InvalidValueError) as error:
                await harness.submit(1, 1, model, language=language)
            assert (error.value.status, error.value.code, error.value.param) == (400, "invalid_value", "language")
        assert len(harness.service.requests) == 0
        assert harness.decoder.decoded == []
        # A worker with no list accepts each language. The NPU worker knows only de.
        cases: tuple[tuple[int, str, str, str], ...] = (
            (2, B_GPU, "xx", B_GPU),
            (3, "b", "pl", B_GPU),
            (4, B_NPU, "de", B_NPU),
        )
        for tag, model, language, worker in cases:
            handle = await harness.submit(tag, 1, model, language=language)
            assert handle.selection.configuration_id == worker
            handle.cancel()
        await settle()

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


def _timed(words: tuple[tuple[str, float, float], ...], language: str | None) -> ChunkResult:
    """Return a chunk result with these words (text, start, end) and one segment for each word."""
    items = tuple(Word(start, end, text) for text, start, end in words)
    segments = tuple(Segment(word.start, word.end, word.word) for word in items)
    return ChunkResult(" ".join(word.word for word in items), language, segments, items)


# A phrase of REPEAT_WORDS words.
PHRASE: tuple[str, ...] = ("to", "jest", "bardzo", "długie", "zdanie", "testowe")


def _repeated(times: int, language: str | None) -> ChunkResult:
    """Return a chunk result with PHRASE times times, with word times inside one chunk of the fake decoder."""
    texts = PHRASE * times
    step = 0.0001
    return _timed(tuple((text, index * step, (index + 1) * step) for index, text in enumerate(texts)), language)


def test_a_combined_chunk_runs_on_both_slots_and_starts_only_when_both_are_free(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        gpu = await harness.submit(1, 1, A2_GPU)
        combo = await harness.submit(2, 2, COMBO)
        npu = await harness.submit(3, 1, B_NPU)
        # The NPU is free, but the combined request also needs the GPU: the newer request gets the NPU.
        assert set(harness.running()) == {(A2_GPU, 100), (B_NPU, 300)}
        await harness.complete(1, 0)
        # The GPU is free, but the NPU is not: the combined chunk waits.
        assert harness.running() == [(B_NPU, 300)]
        await harness.complete(3, 0)
        assert set(harness.running()) == {(A_GPU, 200), (B_NPU, 200)}
        later = await harness.submit(4, 1, A2_GPU)
        # The chunk ends only when both results are there: the GPU stays busy after the primary result.
        await harness.complete_on(A_GPU, 2, 0)
        assert harness.running() == [(B_NPU, 200)]
        assert combo.chunks_done == 0
        await harness.complete_on(B_NPU, 2, 0)
        # The combined request keeps both slots until it is complete.
        assert set(harness.running()) == {(A_GPU, 201), (B_NPU, 201)}
        await harness.complete_on(B_NPU, 2, 1)
        await harness.complete_on(A_GPU, 2, 1)
        result = await combo.result()
        # Without word times, the primary result stays.
        assert result.text == "c200 c201"
        assert tuple(combo.configurations) == (A_GPU, B_NPU)
        assert harness.splitter.calls[1] == (2, 20)
        assert harness.running() == [(A2_GPU, 400)]
        await harness.complete(4, 0)
        for handle in (gpu, npu, later):
            await handle.result()

    _run(tmp_path, body)


def test_a_prompt_with_a_guard_without_the_capability_gives_no_warning(tmp_path: Path) -> None:
    """The primary of COMBO supports the prompt; its guard does not."""
    async def body(harness: Harness) -> None:
        handle = await harness.submit(1, 1, COMBO, priority=True, prompt="word")
        await harness.complete_on(B_NPU, 1, 0, _timed((("ala", 0.0, 0.002),), None))
        await harness.complete_on(A_GPU, 1, 0, _timed((("Ala", 0.0, 0.002),), "pl"))
        assert (await handle.result()).warnings == ()

    _run(tmp_path, body)


def test_a_combined_request_merges_the_primary_and_the_guard_of_each_chunk(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        handle = await harness.submit(1, 2, COMBO, priority=True)
        # Chunk 0: the guard has no word after 4.5 ms; the chunk is 10 ms long. The primary word in this gap goes.
        primary = _timed((("Ala", 0.0, 0.002), ("ma", 0.003, 0.0045), ("Amen.", 0.006, 0.009)), "pl")
        guard = _timed((("ala", 0.0, 0.002), ("ma", 0.0025, 0.0045)), None)
        await harness.complete_on(B_NPU, 1, 0, guard)
        await harness.complete_on(A_GPU, 1, 0, primary)
        # Chunk 1: the primary repeats a phrase: the guard result replaces it, with the language of the primary.
        guard = _timed((("kot", 0.0, 0.004), ("śpi", 0.005, 0.009)), None)
        await harness.complete_on(A_GPU, 1, 1, _repeated(4, "pl"))
        await harness.complete_on(B_NPU, 1, 1, guard)
        result = await handle.result()
        assert result.text == "Ala ma kot śpi"
        assert [segment.language for segment in result.segments] == ["pl"] * 4
        assert result.language == "pl"
        assert tuple(handle.configurations) == (A_GPU, B_NPU)

    _run(tmp_path, body)


def test_the_repetition_check_runs_only_for_a_model_without_no_hallucination(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        primary = await harness.submit(1, 1, A_GPU, priority=True)
        await harness.complete_on(A_GPU, 1, 0, _repeated(5, "pl"))
        assert (await primary.result()).text == " ".join(PHRASE)
        guard = await harness.submit(2, 1, B_GPU, priority=True)
        await harness.complete_on(B_GPU, 2, 0, _repeated(5, None))
        assert (await guard.result()).text == " ".join(PHRASE * 5)

    _run(tmp_path, body)


def test_the_grace_keeps_a_combined_normal_request_from_both_slots(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        priority = await harness.submit(1, 1, COMBO, priority=True)
        combo = await harness.submit(2, 1, COMBO)
        npu = await harness.submit(3, 1, B_NPU)
        # The priority request runs on both slots; the other requests wait.
        assert set(harness.running()) == {(A_GPU, 100), (B_NPU, 100)}
        await harness.complete_on(A_GPU, 1, 0)
        assert harness.running() == [(B_NPU, 100)]
        await harness.complete_on(B_NPU, 1, 0)
        await priority.result()
        # The grace keeps the combined normal request from the NPU too; the request for the NPU runs.
        assert harness.service.scheduler.grace_remaining() == GRACE_S
        assert harness.running() == [(B_NPU, 300)]
        await harness.complete(3, 0)
        await npu.result()
        assert harness.running() == []
        await harness.advance(GRACE_S)
        assert set(harness.running()) == {(A_GPU, 200), (B_NPU, 200)}
        await harness.complete_on(A_GPU, 2, 0)
        await harness.complete_on(B_NPU, 2, 0)
        await combo.result()

    _run(tmp_path, body)


def test_a_failed_guard_chunk_fails_the_combined_request_when_both_chunks_end(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        combo = await harness.submit(1, 2, COMBO)
        waiting_combo = await harness.submit(2, 1, COMBO)
        harness.decoder.gates.close(3)
        decoding = await harness.submit(3, 1, B_NPU)
        failure = ChunkFailedError(B_NPU, FailureReason.LOAD_FAILED, "no model", 1)
        harness.pool.fail(harness.call_on(B_NPU, 1, 0), failure)
        await settle()
        # The primary chunk still runs: the request has not failed yet, and both slots stay busy.
        assert combo.status is RequestState.RUNNING
        assert harness.service.scheduler.busy("NPU") is not None
        await harness.complete_on(A_GPU, 1, 0)
        with pytest.raises(RequestChunkFailedError) as caught:
            await combo.result()
        assert caught.value.cause.configuration_id == B_NPU
        # With load_failed, the ready requests with that worker fail too; a request that decodes does not.
        with pytest.raises(RequestChunkFailedError):
            await waiting_combo.result()
        harness.decoder.gates.open(3)
        await settle()
        await harness.complete(3, 0)
        await decoding.result()
        assert 101 not in harness.started()

    _run(tmp_path, body)


# A chunk of the preprocessing tests: 8 frames of the detector, 0.256 s.
PRE_CHUNK: int = 8 * FRAME_SAMPLES
# The pause of the detector in the frames 2 to 4: the speech parts are [0, 1024) and [2560, 4096).
PAUSE: tuple[float, float] = (2 * FRAME_SAMPLES / SAMPLE_RATE, 5 * FRAME_SAMPLES / SAMPLE_RATE)


async def wait_for(condition: Callable[[], bool]) -> None:
    """Wait in real time until the condition is true, e.g. for a thread of the detector."""
    while not condition():
        await asyncio.sleep(0.001)


def _s(samples: int) -> float:
    return samples / SAMPLE_RATE


def _samples(seconds: float) -> int:
    return round(seconds * SAMPLE_RATE)


@pytest.mark.parametrize("source", ["splitter", "detector"])
def test_the_workers_get_only_the_speech_parts_and_the_times_map_back(tmp_path: Path, source: str) -> None:
    async def main() -> None:
        if source == "splitter":
            harness = Harness(tmp_path / "audio", chunk_samples=PRE_CHUNK, splitter_vad=FakeVad([PAUSE]), margin_s=0.0)
        else:
            harness = Harness(
                tmp_path / "audio", chunk_samples=PRE_CHUNK, vad=FakeVad([PAUSE]), splitter_probabilities=False, margin_s=0.0
            )
        handle = await harness.submit(1, 1, A_GPU, priority=True)
        await wait_for(lambda: bool(harness.pool.running()))
        call = harness.call(1, 0)
        # The worker gets the two speech parts with no gap: 1024 and 1536 samples.
        assert call.audio.size == 2560
        # Joined times: "a" in the first part, "b" in the second part, the segment over both.
        result = _timed((("a", 0.0, _s(512)), ("b", _s(1280), _s(1600))), "pl")
        result = ChunkResult(result.text, "pl", (Segment(0.0, _s(2560), "a b"),), result.words)
        await harness.complete_on(A_GPU, 1, 0, result)
        transcript = await handle.result()
        assert transcript.words is not None
        # The times are in samples, rounded to whole samples.
        assert [(word.word, _samples(word.start), _samples(word.end)) for word in transcript.words] == [
            ("a", 0, 512),
            ("b", 2560 + 256, 2560 + 576),
        ]
        assert [(_samples(segment.start), _samples(segment.end)) for segment in transcript.segments] == [(0, PRE_CHUNK)]
        # The detector of the service runs only if the splitter gives no probabilities.
        assert harness.vad.calls == (1 if source == "detector" else 0)
        assert harness.files() == []

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


def test_a_chunk_with_no_speech_gets_an_empty_result_and_no_worker_runs_it(tmp_path: Path) -> None:
    async def main() -> None:
        # Each request has no speech in its first chunk; the default margin does not reach into it.
        harness = Harness(tmp_path / "audio", chunk_samples=PRE_CHUNK, splitter_vad=FakeVad([(0.0, _s(PRE_CHUNK))]))
        handle = await harness.submit(1, 2, A_GPU, priority=True)
        # The second chunk has only speech: the worker gets the full chunk.
        assert harness.call(1, 1).audio.size == PRE_CHUNK
        await harness.complete(1, 1)
        result = await handle.result()
        assert (result.text, handle.chunks_done, handle.chunks_total) == ("c101", 2, 2)
        await harness.advance(GRACE_S)
        # A request with no speech at all is done with no worker run and starts no grace time.
        silent = await harness.submit(2, 1, A_GPU, priority=True)
        result = await silent.result()
        assert (result.text, result.segments, result.words, result.language) == ("", (), (), None)
        assert silent.status is RequestState.DONE
        assert harness.service.scheduler.grace_remaining() == 0
        assert harness.started() == [101]
        assert harness.files() == []

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


def test_a_request_with_no_speech_completes_without_a_slot(tmp_path: Path) -> None:
    async def main() -> None:
        harness = Harness(tmp_path / "audio", chunk_samples=PRE_CHUNK, splitter_vad=FakeVad([(0.0, _s(PRE_CHUNK))]))
        # A priority request with speech in its second chunk starts the grace time: the GPU takes no normal chunk.
        first = await harness.submit(1, 2, A_GPU, priority=True)
        await harness.complete(1, 1)
        await first.result()
        assert harness.service.scheduler.grace_remaining() > 0
        # A normal request with no speech completes at once, in the grace time, with no worker run.
        silent = await harness.submit(2, 1, A_GPU)
        await settle()
        assert silent.status is RequestState.DONE
        assert (await silent.result()).text == ""
        assert harness.started() == [101]
        assert harness.files() == []

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


def test_without_audio_preprocessing_the_workers_get_the_full_chunk(tmp_path: Path) -> None:
    async def main() -> None:
        silence = FakeVad([(0.0, _s(PRE_CHUNK))])
        harness = Harness(tmp_path / "audio", chunk_samples=PRE_CHUNK, vad=silence, splitter_probabilities=False)
        handle = await harness.submit(1, 1, COMBO, priority=True, audio_preprocessing=False)
        assert [call.audio.size for call in harness.pool.running()] == [PRE_CHUNK, PRE_CHUNK]
        await harness.complete_on(A_GPU, 1, 0)
        await harness.complete_on(B_NPU, 1, 0)
        assert (await handle.result()).text == "c100"
        assert silence.calls == 0

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


def test_a_combined_request_maps_both_results_before_the_merge(tmp_path: Path) -> None:
    async def main() -> None:
        harness = Harness(tmp_path / "audio", chunk_samples=PRE_CHUNK, splitter_vad=FakeVad([PAUSE]), margin_s=0.0)
        handle = await harness.submit(1, 1, COMBO, priority=True)
        assert [call.audio.size for call in harness.pool.running()] == [2560, 2560]
        # The guard has a word only in the first part. After the time map, the primary word of the
        # second part lies in a gap from 0.032 s to the end of the chunk at 0.256 s.
        primary = _timed((("a", 0.0, _s(512)), ("b", _s(1280), _s(1600))), "pl")
        guard = _timed((("a", 0.0, _s(512)),), None)
        await harness.complete_on(A_GPU, 1, 0, primary)
        await harness.complete_on(B_NPU, 1, 0, guard)
        result = await handle.result()
        assert result.text == "a"
        assert result.duration_s == pytest.approx(_s(PRE_CHUNK))

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


class _SlowVad(FakeVad):
    def speech_probabilities(self, audio: Audio) -> Probabilities:
        time.sleep(0.3)
        return super().speech_probabilities(audio)


def test_the_detector_of_the_preprocessing_runs_in_a_thread(tmp_path: Path) -> None:
    async def main() -> None:
        harness = Harness(tmp_path / "audio", chunk_samples=PRE_CHUNK, vad=_SlowVad(), splitter_probabilities=False)
        steps = 0

        async def count() -> None:
            nonlocal steps
            while True:
                await asyncio.sleep(0.02)
                steps += 1

        counter = asyncio.create_task(count())
        handle = await harness.submit(1, 1, A_GPU, priority=True)
        await wait_for(lambda: bool(harness.pool.running()))
        counter.cancel()
        assert steps >= 5
        await harness.complete(1, 0)
        await handle.result()

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))
