"""The interface of an engine provider (DESIGN, section 6.2.2).

An engine provider is one speech engine on one backend. The worker process makes one provider,
loads its model one time and transcribes one chunk at a time.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from gustaw_audio_service.shared import Audio, Capabilities, ChunkResult


class EngineProvider(ABC):
    """One speech engine. The worker calls load one time, then transcribe for each chunk.

    The class methods give the facts of the engine. The configuration reads them with no
    instance and no load.
    """

    @classmethod
    @abstractmethod
    def backends(cls) -> frozenset[str]:
        """Return the backends (items of BACKENDS) that the engine can run on."""

    @classmethod
    @abstractmethod
    def chunk_limit_s(cls) -> float | None:
        """Return the maximum chunk length in seconds that the engine accepts, or None for no limit."""

    @property
    @abstractmethod
    def capabilities(self) -> Capabilities:
        """Return the capabilities. They do not depend on the load."""

    @abstractmethod
    def languages(self, model_dir: Path) -> frozenset[str] | None:
        """Return the language codes that the model of model_dir accepts, or None for no limit.

        The call does not load the model and imports no inference library. The main process
        calls it to validate the language of a request.
        """

    @abstractmethod
    def load(self, model_dir: Path, backend: str, cache_dir: Path | None) -> None:
        """Load the model of model_dir on the backend, an item of backends.

        cache_dir is the folder of the OpenVINO model cache (CACHE_DIR). With None, the provider
        gives no CACHE_DIR to OpenVINO. An error means that the model did not load.
        """

    @abstractmethod
    def transcribe(self, audio: Audio, language: str | None, prompt: str | None) -> ChunkResult:
        """Transcribe one chunk: float32 PCM at SAMPLE_RATE, mono.

        language is an ISO 639-1 code, or None for language detection. prompt is the vocabulary,
        or None. A provider without the capability prompt ignores it. The times of the result
        are from the start of the chunk. An error means that the chunk failed.
        """


# Make a provider that is not loaded. The worker pool gives it to the worker process: it must be
# a module-level class or function, because the spawn start method pickles it.
type EngineFactory = Callable[[], EngineProvider]
