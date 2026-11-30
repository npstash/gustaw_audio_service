"""A fake of the WorkerPool interface for the tests of the service. tests/test_worker_pool_contract.py verifies it.

Each call of run waits for its worker in arrival order, like ProcessWorkerPool. When the call
gets its worker, the fake adds a FakeCall to calls. The test then ends the chunk with complete or
fail. With auto_complete, each chunk ends at once with the result of default_result.
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from gustaw_audio_service.main.worker_pool import WorkerPool
from gustaw_audio_service.shared import (
    SAMPLE_RATE,
    Audio,
    Capabilities,
    ChunkResult,
    Segment,
    UnknownConfigurationError,
    WorkerPoolStoppedError,
    check_audio,
)

CAPABILITIES: Capabilities = Capabilities(language_detection=True, prompt=True, word_times=False)
# The languages of each worker, like fake_engine.LANGUAGES.
LANGUAGES: frozenset[str] = frozenset({"en", "pl"})


def default_result(audio: Audio, language: str | None) -> ChunkResult:
    """Return a result with the text 'c<first sample>' and one segment for the full chunk."""
    text = f"c{audio[0]:g}"
    return ChunkResult(
        text=text,
        language=language or "en",
        segments=(Segment(start=0.0, end=audio.size / SAMPLE_RATE, text=text),),
        words=None,
    )


def _consume_result(task: asyncio.Task[ChunkResult]) -> None:
    """Retrieve the error of a task whose caller was cancelled, so that asyncio does not log it."""
    if not task.cancelled():
        task.exception()


@dataclass
class FakeCall:
    """One chunk on a worker. future gets the result or the error of the chunk."""

    configuration_id: str
    audio: Audio = field(repr=False)
    language: str | None
    prompt: str | None
    future: asyncio.Future[ChunkResult] = field(repr=False)
    # True if the caller was cancelled. The chunk still runs until the test ends it.
    cancelled: bool = False

    @property
    def tag(self) -> float:
        """Return the first sample of the chunk. The tests put a name of the chunk into it."""
        return float(self.audio[0])

    @property
    def done(self) -> bool:
        return self.future.done()


class FakeWorkerPool(WorkerPool):
    """capabilities gives the configuration IDs with a worker and their capabilities.

    languages gives the languages of a configuration; LANGUAGES applies to each other configuration.
    """

    def __init__(
        self,
        capabilities: Mapping[str, Capabilities],
        auto_complete: bool = False,
        languages: Mapping[str, frozenset[str] | None] | None = None,
    ) -> None:
        self._capabilities = dict(capabilities)
        self._languages: dict[str, frozenset[str] | None] = {item: LANGUAGES for item in capabilities}
        self._languages.update(languages or {})
        self._auto_complete = auto_complete
        self._locks = {configuration_id: asyncio.Lock() for configuration_id in capabilities}
        self.calls: list[FakeCall] = []
        self.started = False
        self.stopped = False
        self.restarts: list[str] = []

    @property
    def configuration_ids(self) -> Sequence[str]:
        return tuple(self._capabilities)

    def capabilities(self, configuration_id: str) -> Capabilities:
        if configuration_id not in self._capabilities:
            raise UnknownConfigurationError(configuration_id)
        return self._capabilities[configuration_id]

    def languages(self, configuration_id: str) -> frozenset[str] | None:
        if configuration_id not in self._capabilities:
            raise UnknownConfigurationError(configuration_id)
        return self._languages[configuration_id]

    async def start(self) -> None:
        if self.stopped:
            raise WorkerPoolStoppedError()
        self.started = True

    async def run(self, configuration_id: str, audio: Audio, language: str | None, prompt: str | None) -> ChunkResult:
        lock = self._locks.get(configuration_id)
        if lock is None:
            raise UnknownConfigurationError(configuration_id)
        check_audio(audio)
        if self.stopped:
            raise WorkerPoolStoppedError()
        # The task keeps the chunk on the worker if the caller is cancelled, like ProcessWorkerPool.
        task = asyncio.create_task(self._run(lock, configuration_id, audio, language, prompt))
        task.add_done_callback(_consume_result)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            for call in self.calls:
                if call.audio is audio:
                    call.cancelled = True
            raise

    async def _run(
        self, lock: asyncio.Lock, configuration_id: str, audio: Audio, language: str | None, prompt: str | None
    ) -> ChunkResult:
        async with lock:
            if self.stopped:
                raise WorkerPoolStoppedError()
            future: asyncio.Future[ChunkResult] = asyncio.get_running_loop().create_future()
            call = FakeCall(configuration_id, audio, language, prompt, future)
            self.calls.append(call)
            if self._auto_complete:
                future.set_result(default_result(audio, language))
            return await future

    def running(self) -> list[FakeCall]:
        """Return the calls whose chunk did not end, in the order of their start."""
        return [call for call in self.calls if not call.done]

    def complete(self, call: FakeCall, result: ChunkResult | None = None) -> None:
        """End the chunk of the call with the result, else with default_result."""
        call.future.set_result(result if result is not None else default_result(call.audio, call.language))

    def fail(self, call: FakeCall, error: Exception) -> None:
        """End the chunk of the call with the error."""
        call.future.set_exception(error)

    async def restart(self, configuration_id: str) -> None:
        lock = self._locks.get(configuration_id)
        if lock is None:
            raise UnknownConfigurationError(configuration_id)
        async with lock:
            if self.stopped:
                raise WorkerPoolStoppedError()
            self.restarts.append(configuration_id)

    async def stop(self) -> None:
        self.stopped = True
        for call in self.calls:
            if not call.done:
                call.future.set_exception(WorkerPoolStoppedError())
        await asyncio.sleep(0)
