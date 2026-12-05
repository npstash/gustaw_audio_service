"""Tests of the request list, the chunk scheduler and the transcription of a request (DESIGN, section 6.1.3).

The tests use the fake worker pool of fake_worker_pool.py, and the fake decoder, splitter and
clock of fake_pipeline.py. The configurations are the default set of DESIGN of test_selection.py:
four workers, and the configurations whisper and parakeet with open parts. A chunk ends only
when the test ends it.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

import pytest

import fake_pipeline
from fake_pipeline import FakeClock, FakeDecoder, FakeSplitter, chunk_tag, upload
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
from gustaw_audio_service.main.merger import OverlapMerger
from gustaw_audio_service.main.requests import SAMPLE_BYTES, RequestList
from gustaw_audio_service.main.service import PROMPT_IGNORED, ScheduledTranscriptionService
from gustaw_audio_service.main.transcription import RequestHandle, RequestState, TranscriptionForm
from gustaw_audio_service.shared import Capabilities, ChunkFailedError, FailureReason
from test_selection import (
    CONFIGURATIONS,
    DEFAULT_CONFIG,
    LARGE,
    MODELS,
    PARAKEET_GPU,
    PARAKEET_NPU,
    TURBO,
    WORKER_CAPABILITIES,
    WORKER_LANGUAGES,
    WORKERS,
)

GRACE_S: float = 60.0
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
    ) -> None:
        self.folder = folder
        self.pool = FakeWorkerPool(capabilities or WORKER_CAPABILITIES, languages={**WORKER_LANGUAGES, **(languages or {})})
        self.decoder = FakeDecoder(folder)
        self.splitter = FakeSplitter()
        self.clock = FakeClock()
        self.service = ScheduledTranscriptionService(
            configurations=CONFIGURATIONS,
            models=MODELS,
            default_config=DEFAULT_CONFIG,
            requests=RequestList(limit, non_priority_limit, 5, max_memory_bytes, priority_reserve_bytes),
            grace_s=GRACE_S,
            decoder=self.decoder,
            splitter=self.splitter,
            merger=OverlapMerger(2),
            pool=self.pool,
            clock=self.clock,
        )

    async def submit(
        self,
        tag: int,
        chunks: int,
        model: str,
        preferences: str | None = None,
        language: str | None = None,
        prompt: str | None = None,
    ) -> RequestHandle:
        handle = await self.service.submit(upload(tag, chunks), TranscriptionForm(model, preferences, language, prompt))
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


def _failure(reason: FailureReason, configuration_id: str = LARGE) -> ChunkFailedError:
    return ChunkFailedError(configuration_id, reason, "fake failure", 2)


def test_selection_errors_raise_at_once_and_add_no_request(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        with pytest.raises(ModelNotFoundError):
            await harness.submit(1, 1, "whisper-tiny")
        with pytest.raises(InvalidValueError):
            await harness.submit(1, 1, TURBO, "performance")
        with pytest.raises(InvalidValueError):
            await harness.submit(1, 1, "auto", "speed")
        with pytest.raises(InvalidValueError):
            await harness.submit(1, 1, "parakeet", language="ja")
        assert len(harness.service.requests) == 0
        assert harness.decoder.decoded == []

    _run(tmp_path, body)


def test_request_list_limits(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        handles = []
        for tag in range(1, 5):
            harness.decoder.gates.close(tag)
            handles.append(await harness.submit(tag, 1, LARGE, "background" if tag == 4 else None))
        # Four requests that are not priority requests decode: the fifth one is over the limit.
        with pytest.raises(RequestListFullError) as full:
            await harness.submit(5, 1, LARGE)
        assert (full.value.status, full.value.error_type, full.value.code) == (429, "rate_limit_error", "request_list_full")
        assert full.value.retry_after_s == 5
        for tag in range(5, 9):
            harness.decoder.gates.close(tag)
            handles.append(await harness.submit(tag, 1, "auto", "priority"))
        with pytest.raises(RequestListFullError):
            await harness.submit(9, 1, "auto", "priority")
        assert len(harness.service.requests) == 8
        handles[0].cancel()
        harness.decoder.gates.close(10)
        handles.append(await harness.submit(10, 1, LARGE))
        assert len(harness.service.requests) == 8
        harness.service.close()
        await settle()

    _run(tmp_path, body)


def test_priority_request_excludes_other_requests_also_during_its_decode(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        normal = await harness.submit(1, 2, LARGE)
        background = await harness.submit(2, 2, "parakeet", "background")
        assert harness.running() == [(LARGE, 100), (PARAKEET_NPU, 200)]
        harness.decoder.gates.close(3)
        priority = await harness.submit(3, 1, "auto", "priority")
        # A running chunk is not stopped. After it, no chunk of another request starts on either slot.
        await harness.complete(1, 0)
        await harness.complete(2, 0)
        assert harness.running() == []
        harness.decoder.gates.open(3)
        await settle()
        # The worker of the priority request is on the GPU: the NPU stays free.
        assert harness.running() == [(TURBO, 300)]
        await harness.complete(3, 0)
        assert (await priority.result()).text == "c300"
        # The NPU stays in use in the grace time.
        assert harness.running() == [(PARAKEET_NPU, 201)]
        await harness.complete(2, 1)
        await background.result()
        await harness.advance(GRACE_S)
        await harness.complete(1, 1)
        await normal.result()

    _run(tmp_path, body)


def test_priority_requests_run_in_arrival_order_one_chunk_at_a_time_and_lock_each_slot(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        first = await harness.submit(1, 2, PARAKEET_NPU, "priority")
        second = await harness.submit(2, 1, "parakeet", "priority")
        normal = await harness.submit(3, 1, LARGE)
        # The first priority request runs on the NPU. The GPU stays free for the other requests.
        assert harness.running() == [(PARAKEET_NPU, 100)]
        await harness.complete(1, 0)
        assert harness.running() == [(PARAKEET_NPU, 101)]
        await harness.complete(1, 1)
        result = await first.result()
        assert [segment.text for segment in result.segments] == ["c100", "c101"]
        assert tuple(first.configurations) == (PARAKEET_NPU,)
        # The second priority request then gets its worker on the GPU.
        assert harness.running() == [(PARAKEET_GPU, 200)]
        await harness.complete(2, 0)
        await second.result()
        # The grace time blocks the GPU for the normal request.
        assert harness.running() == []
        await harness.advance(GRACE_S)
        assert harness.running() == [(LARGE, 300)]
        await harness.complete(3, 0)
        await normal.result()
        assert harness.started() == [100, 101, 200, 300]

    _run(tmp_path, body)


def test_a_running_chunk_of_a_priority_request_locks_each_slot_also_after_its_end(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        priority = await harness.submit(1, 2, PARAKEET_NPU, "priority")
        normal = await harness.submit(2, 1, LARGE)
        assert harness.running() == [(PARAKEET_NPU, 100)]
        priority.cancel()
        await settle()
        # The request ended, but its chunk still runs: the GPU stays locked.
        assert harness.running() == [(PARAKEET_NPU, 100)]
        await harness.complete(1, 0)
        # The end of the chunk starts the grace time.
        assert harness.service.scheduler.grace_remaining() == GRACE_S
        assert harness.running() == []
        await harness.advance(GRACE_S)
        assert harness.running() == [(LARGE, 200)]
        await harness.complete(2, 0)
        await normal.result()
        with pytest.raises(RequestCancelledError):
            await priority.result()

    _run(tmp_path, body)


def test_a_request_runs_each_chunk_on_its_worker_in_the_order_of_the_audio(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        handle = await harness.submit(1, 3, "parakeet", "background")
        # The GPU is free, but the request uses only its worker on the NPU, one chunk at a time.
        for index in range(3):
            assert harness.running() == [(PARAKEET_NPU, 100 + index)]
            await harness.complete(1, index)
        result = await handle.result()
        assert result.text == "c100 c101 c102"
        assert tuple(handle.configurations) == (PARAKEET_NPU,)
        assert harness.splitter.calls == [(1, 20)]

    _run(tmp_path, body)


@pytest.mark.parametrize("ending", ["done", "failed", "cancelled"])
def test_grace_starts_at_the_end_of_the_last_chunk_and_blocks_only_the_gpu(tmp_path: Path, ending: str) -> None:
    async def body(harness: Harness) -> None:
        priority = await harness.submit(1, 1, "auto", "priority")
        normal = await harness.submit(2, 1, LARGE)
        background = await harness.submit(3, 1, "parakeet", "background")
        assert harness.running() == [(TURBO, 100)]
        if ending == "cancelled":
            priority.cancel()
            await settle()
        await harness.advance(30)
        # The grace time did not start: the chunk of the priority request still runs.
        if ending == "failed":
            harness.pool.fail(harness.call(1, 0), _failure(FailureReason.ERROR, TURBO))
            await settle()
        else:
            await harness.complete(1, 0)
        # The NPU takes the background request at once; the GPU waits for the grace time.
        assert harness.running() == [(PARAKEET_NPU, 300)]
        await harness.complete(3, 0)
        await background.result()
        await harness.advance(GRACE_S - 1)
        assert harness.running() == []
        await harness.advance(1)
        assert harness.running() == [(LARGE, 200)]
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
        priority = await harness.submit(1, 1, "auto", "priority")
        normal = await harness.submit(2, 1, LARGE)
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
        assert harness.running() == [(LARGE, 200)]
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
        priority = await harness.submit(1, 2, "auto", "priority")
        normal = await harness.submit(2, 1, LARGE)
        await harness.complete(1, 0)
        assert harness.running() == [(TURBO, 101)]
        if ending == "failed":
            harness.pool.fail(harness.call(1, 1), _failure(FailureReason.ERROR, TURBO))
            await settle()
        else:
            priority.cancel()
            await settle()
            # The chunk that runs still blocks the GPU.
            assert harness.running() == [(TURBO, 101)]
            await harness.complete(1, 1)
        # The grace time starts at the end of the last chunk.
        assert harness.service.scheduler.grace_remaining() == GRACE_S
        assert harness.running() == []
        await harness.advance(GRACE_S - 1)
        assert harness.running() == []
        await harness.advance(1)
        assert harness.running() == [(LARGE, 200)]
        await harness.complete(2, 0)
        await normal.result()
        expected: type[Exception] = RequestChunkFailedError if ending == "failed" else RequestCancelledError
        with pytest.raises(expected):
            await priority.result()

    _run(tmp_path, body)


def test_normal_requests_run_by_readiness_and_keep_the_gpu(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        harness.decoder.gates.close(1)
        older = await harness.submit(1, 1, LARGE)
        newer = await harness.submit(2, 2, LARGE)
        # The scheduler skips the older request: it is not ready.
        assert harness.running() == [(LARGE, 200)]
        harness.decoder.gates.open(1)
        await settle()
        # The newer request started: it keeps the GPU until it is complete.
        await harness.complete(2, 0)
        assert harness.running() == [(LARGE, 201)]
        await harness.complete(2, 1)
        assert harness.running() == [(LARGE, 100)]
        await harness.complete(1, 0)
        await older.result()
        await newer.result()
        assert harness.started() == [200, 201, 100]

    _run(tmp_path, body)


def test_background_request_keeps_the_npu_and_runs_beside_a_normal_request(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        harness.decoder.gates.close(1)
        older = await harness.submit(1, 1, "parakeet", "background")
        newer = await harness.submit(2, 2, "parakeet", "background")
        normal = await harness.submit(3, 1, LARGE)
        assert set(harness.running()) == {(LARGE, 300), (PARAKEET_NPU, 200)}
        harness.decoder.gates.open(1)
        await settle()
        await harness.complete(2, 0)
        assert set(harness.running()) == {(LARGE, 300), (PARAKEET_NPU, 201)}
        await harness.complete(2, 1)
        assert set(harness.running()) == {(LARGE, 300), (PARAKEET_NPU, 100)}
        await harness.complete(1, 0)
        await harness.complete(3, 0)
        for handle in (older, newer, normal):
            await handle.result()

    _run(tmp_path, body)


def test_a_normal_request_takes_the_npu_after_one_chunk_of_a_background_request(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        background = await harness.submit(1, 2, "parakeet", "background")
        assert harness.running() == [(PARAKEET_NPU, 100)]
        normal = await harness.submit(2, 1, PARAKEET_NPU)
        # The background request keeps the NPU only against its own class: the normal request gets it next.
        await harness.complete(1, 0)
        assert harness.running() == [(PARAKEET_NPU, 200)]
        await harness.complete(2, 0)
        await normal.result()
        assert harness.running() == [(PARAKEET_NPU, 101)]
        await harness.complete(1, 1)
        await background.result()
        assert harness.started() == [100, 200, 101]

    _run(tmp_path, body)


def test_a_normal_request_takes_the_gpu_after_one_chunk_of_a_background_request(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        harness.decoder.gates.close(1)
        harness.decoder.gates.close(2)
        background = await harness.submit(1, 3, LARGE, "background")
        normal = await harness.submit(2, 1, LARGE)
        harness.decoder.gates.open(1)
        await settle()
        # The worker of the background request is on the GPU.
        assert harness.running() == [(LARGE, 100)]
        harness.decoder.gates.open(2)
        await settle()
        # A normal request waits: it gets the GPU after the chunk that runs.
        await harness.complete(1, 0)
        assert harness.running() == [(LARGE, 200)]
        await harness.complete(2, 0)
        await normal.result()
        assert harness.running() == [(LARGE, 101)]
        await harness.complete(1, 1)
        await harness.complete(1, 2)
        await background.result()
        assert harness.started() == [100, 200, 101, 102]

    _run(tmp_path, body)


def test_cancel_of_a_request_with_a_running_chunk(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        first = await harness.submit(1, 3, LARGE)
        assert harness.running() == [(LARGE, 100)]
        audio = harness.decoder.decoded[0]
        first.cancel()
        # The request leaves the request list at once, and its audio is deleted.
        assert first.cancelled
        assert len(harness.service.requests) == 0
        assert audio.closed and not audio.path.exists()
        second = await harness.submit(2, 1, LARGE)
        # The running chunk is not stopped: the slot stays busy until it ends.
        assert harness.running() == [(LARGE, 100)]
        await harness.complete(1, 0)
        assert harness.running() == [(LARGE, 200)]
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
        decoding = await harness.submit(1, 1, LARGE)
        decoding.cancel()
        await settle()
        assert harness.decoder.cancelled == [1]
        with pytest.raises(RequestCancelledError):
            await decoding.result()
        harness.splitter.gates.close(2)
        splitting = await harness.submit(2, 1, LARGE)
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
        failing = await harness.submit(3, 1, LARGE)
        failing.cancel()
        harness.splitter.gates.open(3)
        await settle()
        assert harness.files() == []
        with pytest.raises(RequestCancelledError):
            await failing.result()

    _run(tmp_path, body)


def test_close_cancels_each_request_and_rejects_a_later_submit(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        running = await harness.submit(1, 2, LARGE)
        harness.decoder.gates.close(2)
        decoding = await harness.submit(2, 1, LARGE)
        # The task of this request does not start before close.
        not_started = await harness.service.submit(upload(3, 1), TranscriptionForm(TURBO, "priority"))
        harness.service.close()
        await settle()
        assert len(harness.service.requests) == 0
        assert harness.decoder.cancelled == [2]
        assert [audio.closed for audio in harness.decoder.decoded] == [True]
        assert harness.service._prepare_tasks == {}
        with pytest.raises(RuntimeError):
            await harness.service.submit(upload(4, 1), TranscriptionForm(LARGE))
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
        failing = await harness.submit(1, 3, LARGE)
        background = await harness.submit(2, 2, "parakeet", "background")
        other = await harness.submit(3, 1, LARGE)
        harness.pool.fail(harness.call(1, 0), _failure(FailureReason.ERROR))
        await settle()
        assert failing.status is RequestState.FAILED
        with pytest.raises(RequestChunkFailedError) as caught:
            await failing.result()
        assert (caught.value.status, caught.value.error_type, caught.value.code) == (500, "server_error", "chunk_failed")
        assert caught.value.cause.reason is FailureReason.ERROR
        assert failing.error is caught.value
        # The other chunks of the failed request do not run. The other requests continue.
        assert set(harness.running()) == {(LARGE, 300), (PARAKEET_NPU, 200)}
        await harness.complete(3, 0)
        await harness.complete(2, 0)
        await harness.complete(2, 1)
        await other.result()
        await background.result()
        assert 101 not in harness.started()

    _run(tmp_path, body)


def test_load_failed_fails_the_waiting_requests_of_that_worker(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        failing = await harness.submit(1, 2, LARGE)
        waiting = await harness.submit(2, 1, LARGE)
        other_worker = await harness.submit(3, 1, TURBO)
        harness.decoder.gates.close(4)
        decoding = await harness.submit(4, 1, LARGE)
        # The configuration whisper has another worker, but the request never moves to it.
        open_parts = await harness.submit(5, 1, "whisper", "accurate")
        assert open_parts.selection.configuration_id == LARGE
        harness.pool.fail(harness.call(1, 0), ChunkFailedError(LARGE, FailureReason.LOAD_FAILED, "no model", 1))
        await settle()
        with pytest.raises(RequestChunkFailedError):
            await failing.result()
        with pytest.raises(RequestChunkFailedError) as caught:
            await waiting.result()
        assert caught.value.cause.reason is FailureReason.LOAD_FAILED
        assert caught.value.cause.attempts == 0
        with pytest.raises(RequestChunkFailedError):
            await open_parts.result()
        # A request on another worker and a request that decodes do not fail.
        assert harness.running() == [(TURBO, 300)]
        harness.decoder.gates.open(4)
        await settle()
        await harness.complete(3, 0)
        await other_worker.result()
        assert harness.running() == [(LARGE, 400)]
        await harness.complete(4, 0)
        await decoding.result()

    _run(tmp_path, body, non_priority_limit=5)


def test_progress_state_language_and_result(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        harness.decoder.gates.close(1)
        handle = await harness.submit(1, 3, LARGE, language="pl", prompt="Gustaw")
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
        assert tuple(handle.configurations) == (LARGE,)
        assert handle.selection.model_id == LARGE
        assert len(harness.service.requests) == 0

    _run(tmp_path, body)


def test_a_prompt_without_the_capability_gives_a_warning(tmp_path: Path) -> None:
    no_prompt = Capabilities(language_detection=True, prompt=False, word_times=True)
    capabilities = {item: (no_prompt if item == LARGE else WORKER_CAPABILITIES[item]) for item in WORKERS}

    async def body(harness: Harness) -> None:
        results = []
        cases: tuple[tuple[int, str, str | None, str | None], ...] = (
            (1, LARGE, None, "word"),
            (2, LARGE, None, None),
            (3, TURBO, None, "word"),
            # No candidate of no_hallucination has the capability prompt: the selection keeps parakeet-gpu.
            (4, "auto", "no_hallucination", "word"),
        )
        for tag, model, preferences, prompt in cases:
            handle = await harness.submit(tag, 1, model, preferences, prompt=prompt)
            await harness.complete(tag, 0)
            results.append(await handle.result())
            if tag == 4:
                assert tuple(handle.configurations) == (PARAKEET_GPU,)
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
        first = await harness.submit(1, 2, LARGE)
        # A request that is not a priority request can use the limit less the reserve.
        assert harness.decoder.max_samples[1] == _max_samples(3 * CHUNK_BYTES + SLACK_BYTES)
        too_large = await harness.submit(2, 2, LARGE)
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
        fits = await harness.submit(3, 1, LARGE)
        assert fits.status is RequestState.QUEUED
        # A priority request can also use the reserve.
        priority_too_large = await harness.submit(4, 3, "auto", "priority")
        assert harness.decoder.max_samples[4] == _max_samples(2 * CHUNK_BYTES + SLACK_BYTES)
        with pytest.raises(RequestMemoryError):
            await priority_too_large.result()
        await harness.submit(5, 2, "auto", "priority")
        assert len(harness.service.requests) == 3
        # The list holds 5 chunks of decoded audio: only the upload of a request fits.
        full = await harness.submit(6, 1, "auto", "priority")
        assert harness.decoder.max_samples[6] == _max_samples(SLACK_BYTES)
        with pytest.raises(RequestMemoryError):
            await full.result()
        # A request that leaves the list frees its memory.
        first.cancel()
        await harness.submit(7, 1, "auto", "priority")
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
            await harness.service.submit(large_upload, TranscriptionForm(LARGE))
        assert caught.value.free_bytes == CHUNK_BYTES
        assert len(harness.service.requests) == 0
        # A priority request can use the reserve for its upload.
        await harness.service.submit(large_upload, TranscriptionForm("auto", "priority"))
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
        first = await harness.submit(1, 2, LARGE)
        second = await harness.submit(2, 2, LARGE)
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
        handle = await harness.service.submit(fake_pipeline.BAD, TranscriptionForm(LARGE))
        await settle()
        with pytest.raises(DecodeFailedError) as caught:
            await handle.result()
        assert (caught.value.status, caught.value.code) == (400, "decode_failed")
        assert handle.status is RequestState.FAILED
        harness.splitter.fail_tags.add(2)
        split = await harness.submit(2, 1, LARGE)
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
            default_config=DEFAULT_CONFIG,
            requests=RequestList(8, 4, 5),
            grace_s=GRACE_S,
            decoder=FakeDecoder(tmp_path),
            splitter=FakeSplitter(),
            merger=OverlapMerger(2),
            pool=FakeWorkerPool({TURBO: WORKER_CAPABILITIES[TURBO]}),
            clock=FakeClock(),
        )


def test_the_language_filters_the_candidates_before_the_labels(tmp_path: Path) -> None:
    async def main() -> None:
        languages: dict[str, frozenset[str] | None] = {PARAKEET_NPU: frozenset({"de"}), PARAKEET_GPU: None}
        harness = Harness(tmp_path / "audio", languages=languages)
        for model, language in ((TURBO, "xx"), ("whisper", "de")):
            with pytest.raises(InvalidValueError) as error:
                await harness.submit(1, 1, model, language=language)
            assert (error.value.status, error.value.code, error.value.param) == (400, "invalid_value", "language")
        assert len(harness.service.requests) == 0
        assert harness.decoder.decoded == []
        # A worker with no list accepts each language. The NPU worker knows only de.
        cases: tuple[tuple[int, str, str | None, str, str], ...] = (
            (2, PARAKEET_GPU, None, "xx", PARAKEET_GPU),
            (3, "parakeet", "background", "pl", PARAKEET_GPU),
            (4, "parakeet", "background", "de", PARAKEET_NPU),
        )
        for tag, model, preferences, language, worker in cases:
            handle = await harness.submit(tag, 1, model, preferences, language=language)
            assert handle.selection.configuration_id == worker
            handle.cancel()
        await settle()

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))
