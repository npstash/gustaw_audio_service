"""The value types, the errors and the openvino import guard that the main process and the worker share.

This module imports no other module of the package. Each component can import it without an
import cycle. DESIGN, sections 6.2.2 and 6.2.3, defines the types.
"""
from __future__ import annotations

import enum
import importlib.abc
import importlib.machinery
import sys
import types
from collections.abc import Sequence
from dataclasses import dataclass

import numpy
import numpy.typing

# The sample rate of each chunk, in Hz. A chunk is float32 PCM, mono.
SAMPLE_RATE: int = 16000

# PARAKEET_WINDOW: the static input length of the Parakeet encoder, in seconds. A parakeet
# configuration with a longer max_chunk_s is not valid. The configuration and the provider use it.
PARAKEET_WINDOW_S: float = 30.0

# The audio of one chunk: a one-dimensional array of float32 samples at SAMPLE_RATE, mono.
type Audio = numpy.typing.NDArray[numpy.float32]


def check_audio(audio: object) -> None:
    """Raise ValueError if the audio is not a one-dimensional float32 array with samples."""
    if not isinstance(audio, numpy.ndarray):
        raise ValueError("the audio must be a numpy array")
    if audio.dtype != numpy.float32 or audio.ndim != 1:
        raise ValueError(f"the audio must be one-dimensional float32, not {audio.ndim}-dimensional {audio.dtype}")
    if audio.size == 0:
        raise ValueError("the audio has no samples")


def audio_duration(audio: Audio) -> float:
    """Return the length of the audio in seconds."""
    return float(audio.size) / SAMPLE_RATE


# The model conversion tool of openvino. The import of openvino imports it, and it then sends
# telemetry from a process that multiprocessing makes with fork.
OPENVINO_CONVERSION_MODULE: str = "openvino.tools.ovc"


class _BlockConversionTool(importlib.abc.MetaPathFinder):
    """Make the import of OPENVINO_CONVERSION_MODULE and of its submodules fail."""

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: types.ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname == OPENVINO_CONVERSION_MODULE or fullname.startswith(OPENVINO_CONVERSION_MODULE + "."):
            raise ModuleNotFoundError(f"the service blocks {fullname}", name=fullname)
        return None


def block_openvino_telemetry() -> None:
    """Prevent the import of the model conversion tool of openvino, and with it the telemetry.

    Call this function before the first import of openvino or openvino_genai. The import of
    openvino then ignores the missing tool. The service does not convert models. A second call
    has no effect.
    """
    if not any(isinstance(finder, _BlockConversionTool) for finder in sys.meta_path):
        sys.meta_path.insert(0, _BlockConversionTool())


@dataclass(frozen=True)
class Capabilities:
    """The functions of an engine provider (DESIGN, section 6.1.1, "Configurations")."""

    language_detection: bool
    prompt: bool
    word_times: bool

    def names(self) -> tuple[str, ...]:
        """Return the names of the capabilities that are true, in the order of DESIGN."""
        flags = (
            ("language_detection", self.language_detection),
            ("prompt", self.prompt),
            ("word_times", self.word_times),
        )
        return tuple(name for name, value in flags if value)


@dataclass(frozen=True)
class Segment:
    """A part of the text of a chunk. The times are in seconds from the start of the chunk."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Word:
    """One word of a chunk. The times are in seconds from the start of the chunk."""

    start: float
    end: float
    word: str


@dataclass(frozen=True)
class ChunkResult:
    """The result of one chunk (DESIGN, section 6.2.2)."""

    text: str
    language: str | None
    segments: tuple[Segment, ...]
    words: tuple[Word, ...] | None


class FailureReason(enum.Enum):
    """The cause of a failed chunk (DESIGN, section 6.1.1, "Failures")."""

    # The engine provider raised an error.
    ERROR = "error"
    # The worker process ended.
    EXIT = "exit"
    # The worker gave no result in CHUNK_TIMEOUT.
    TIMEOUT = "timeout"
    # The new worker after a failure did not load its model.
    LOAD_FAILED = "load_failed"


class ChunkFailedError(Exception):
    """A chunk failed, also after the one retry of the worker pool. The request fails."""

    def __init__(self, configuration_id: str, reason: FailureReason, detail: str, attempts: int) -> None:
        super().__init__(f"{configuration_id}: chunk failed after {attempts} attempts ({reason.value}): {detail}")
        self.configuration_id = configuration_id
        self.reason = reason
        self.detail = detail
        self.attempts = attempts


class WorkerLoadError(Exception):
    """A worker did not load its model."""

    def __init__(self, configuration_id: str, detail: str) -> None:
        super().__init__(f"{configuration_id}: the model did not load: {detail}")
        self.configuration_id = configuration_id
        self.detail = detail


class WorkerPoolStoppedError(Exception):
    """The worker pool is stopped. It runs no chunk."""


class UnknownConfigurationError(KeyError):
    """The worker pool has no worker for the configuration ID."""
