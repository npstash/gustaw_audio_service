"""Fake engine providers for the tests of the configuration, the worker and the worker pool.

The configuration of a test gives a fake provider with a reference, e.g. "fake_engine:FakeEngine".
The first sample of a chunk selects the behaviour (the constants below). The fake writes its
loads and its state into state_dir: each worker process is a new process, so the state must be
in files. The spawn start method pickles functools.partial of this class.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy

from gustaw_audio_service.shared import BACKENDS, GPU, Audio, Capabilities, ChunkResult, Segment, Word, audio_duration
from gustaw_audio_service.worker.engine import EngineProvider

OK: float = 0.0
ERROR: float = 1.0
EXIT: float = 2.0
HANG: float = 3.0
EXIT_ONCE: float = 4.0
HANG_ONCE: float = 5.0
SLOW: float = 6.0

EXIT_CODE: int = 3
LOADS_FILE: str = "loads"
SLOW_S: float = 1.0
HANG_S: float = 60.0

CAPABILITIES: Capabilities = Capabilities(language_detection=True, prompt=False, word_times=True)
# The languages of each model of the fake.
LANGUAGES: frozenset[str] = frozenset({"en", "pl"})
# The chunk limit of FakeLimitedEngine, in seconds.
CHUNK_LIMIT_S: float = 20.0


def chunk(behaviour: float, samples: int = 1600) -> Audio:
    """Return a chunk whose first sample selects the behaviour."""
    audio = numpy.zeros(samples, dtype=numpy.float32)
    audio[0] = behaviour
    return audio


def loads(state_dir: Path) -> list[str]:
    """Return one line for each load: the model folder, the backend, the cache folder or "" and NEO_CACHE_DIR."""
    path = state_dir / LOADS_FILE
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


class FakeEngine(EngineProvider):
    """An engine provider. Load number fail_load_from and each later load fails.

    Load number slow_load_from and each later load take load_s before they end.
    """

    def __init__(
        self,
        state_dir: Path,
        fail_load_from: int | None = None,
        slow_load_from: int | None = None,
        load_s: float = SLOW_S,
    ) -> None:
        self._state_dir = state_dir
        self._fail_load_from = fail_load_from
        self._slow_load_from = slow_load_from
        self._load_s = load_s

    @classmethod
    def backends(cls) -> frozenset[str]:
        return frozenset(BACKENDS)

    @classmethod
    def chunk_limit_s(cls) -> float | None:
        return None

    @property
    def capabilities(self) -> Capabilities:
        return CAPABILITIES

    def languages(self, model_dir: Path) -> frozenset[str] | None:
        return LANGUAGES

    def load(self, model_dir: Path, backend: str, cache_dir: Path | None) -> None:
        number = len(loads(self._state_dir)) + 1
        cache = "" if cache_dir is None else str(cache_dir)
        with (self._state_dir / LOADS_FILE).open("a", encoding="utf-8") as file:
            file.write(f"{model_dir}|{backend}|{cache}|{os.environ.get('NEO_CACHE_DIR', '')}\n")
        if self._slow_load_from is not None and number >= self._slow_load_from:
            time.sleep(self._load_s)
        if self._fail_load_from is not None and number >= self._fail_load_from:
            raise RuntimeError(f"fake load failure {number}")

    def _first_time(self, name: str) -> bool:
        marker = self._state_dir / name
        if marker.exists():
            return False
        marker.touch()
        return True

    def transcribe(self, audio: Audio, language: str | None, prompt: str | None) -> ChunkResult:
        behaviour = float(audio[0])
        if behaviour == ERROR:
            raise RuntimeError("fake transcribe failure")
        if behaviour == EXIT or (behaviour == EXIT_ONCE and self._first_time("exit-once")):
            os._exit(EXIT_CODE)
        if behaviour == HANG or (behaviour == HANG_ONCE and self._first_time("hang-once")):
            time.sleep(HANG_S)
        if behaviour == SLOW:
            time.sleep(SLOW_S)
        duration = audio_duration(audio)
        text = f"samples {audio.size} prompt {prompt or '-'}"
        return ChunkResult(
            text=text,
            language=language or "en",
            segments=(Segment(start=0.0, end=duration, text=text),),
            words=(Word(start=0.0, end=duration, word="samples"),),
        )


class FakeGpuEngine(FakeEngine):
    """A fake engine that runs only on the GPU."""

    @classmethod
    def backends(cls) -> frozenset[str]:
        return frozenset({GPU})


class FakeLimitedEngine(FakeEngine):
    """A fake engine with the chunk limit CHUNK_LIMIT_S."""

    @classmethod
    def chunk_limit_s(cls) -> float | None:
        return CHUNK_LIMIT_S
