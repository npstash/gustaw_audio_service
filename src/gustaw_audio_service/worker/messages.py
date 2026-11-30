"""The messages on the pipe between the main process and a worker (DESIGN, section 6.2.4).

Each message is a dataclass. The pipe pickles it. The audio of a chunk is a float32 numpy array.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from gustaw_audio_service.shared import Audio, ChunkResult


@dataclass(frozen=True, eq=False)
class TranscribeRequest:
    """Main process to worker: transcribe one chunk."""

    chunk_id: int
    audio: Audio = field(repr=False)
    language: str | None
    prompt: str | None


@dataclass(frozen=True)
class Shutdown:
    """Main process to worker: end the process."""


@dataclass(frozen=True)
class Ready:
    """Worker to main process: the model is loaded."""


@dataclass(frozen=True)
class LoadFailed:
    """Worker to main process: the model did not load. The worker then ends."""

    error: str


@dataclass(frozen=True)
class ChunkDone:
    """Worker to main process: the result of a chunk."""

    chunk_id: int
    result: ChunkResult


@dataclass(frozen=True)
class ChunkError:
    """Worker to main process: the engine provider raised an error for a chunk."""

    chunk_id: int
    error: str


type ToWorker = TranscribeRequest | Shutdown
type FromWorker = Ready | LoadFailed | ChunkDone | ChunkError


class MessageError(Exception):
    """An object on the pipe is not a message of the expected direction."""


def to_worker(value: object) -> ToWorker:
    """Return the value as a message to a worker. Raise MessageError for another object."""
    if isinstance(value, (TranscribeRequest, Shutdown)):
        return value
    raise MessageError(f"not a message to a worker: {type(value).__name__}")


def from_worker(value: object) -> FromWorker:
    """Return the value as a message from a worker. Raise MessageError for another object."""
    if isinstance(value, (Ready, LoadFailed, ChunkDone, ChunkError)):
        return value
    raise MessageError(f"not a message from a worker: {type(value).__name__}")


def describe_error(error: BaseException) -> str:
    """Return the type and the text of an error, for a message."""
    text = str(error)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__
