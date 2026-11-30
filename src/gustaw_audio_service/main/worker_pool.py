"""The interface of the worker pool (DESIGN, section 6.2.3).

The chunk scheduler and the api use only this interface. ProcessWorkerPool of process_pool.py
implements it.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from gustaw_audio_service.shared import Audio, Capabilities, ChunkResult


class WorkerPool(ABC):
    """One worker for each configuration with a backend. Each worker runs one chunk at a time.

    Use the functions in the event loop of the main process. No function blocks the loop.
    """

    @property
    @abstractmethod
    def configuration_ids(self) -> Sequence[str]:
        """Return the IDs of the configurations that have a worker."""

    @abstractmethod
    async def start(self) -> None:
        """Start each worker and wait until each one has loaded its model.

        Raise WorkerLoadError if a model does not load. The pool then stops each worker. A
        cancellation of the call does not stop the load: call stop to end it.
        """

    @abstractmethod
    def capabilities(self, configuration_id: str) -> Capabilities:
        """Return the capabilities of the worker of the configuration.

        Raise UnknownConfigurationError for an ID that has no worker.
        """

    @abstractmethod
    def languages(self, configuration_id: str) -> frozenset[str] | None:
        """Return the language codes that the model of the configuration accepts, or None for no limit.

        The call does not load a model. Raise UnknownConfigurationError for an ID that has no worker.
        """

    @abstractmethod
    async def run(self, configuration_id: str, audio: Audio, language: str | None, prompt: str | None) -> ChunkResult:
        """Transcribe one chunk on the worker of the configuration and return its result.

        The times of the result are from the start of the chunk. A worker runs one chunk at a
        time: a second call for the same worker waits. A chunk that fails runs again one time on
        a new worker, before each other chunk of that worker. Raise ChunkFailedError if the chunk
        fails again or if the new worker does not load its model. A cancellation of the call
        does not stop the chunk: the worker finishes it, and the pool ignores the result.

        Raise UnknownConfigurationError for an ID that has no worker, ValueError for audio that
        is not one-dimensional float32 with samples, and WorkerPoolStoppedError after stop.
        """

    @abstractmethod
    async def restart(self, configuration_id: str) -> None:
        """Stop the worker of the configuration, start a new one and wait until it is ready.

        The call waits for a chunk that runs. Raise WorkerLoadError if the model does not load;
        the next call of run then starts the worker again. A cancellation of the call does not
        stop the load. Raise WorkerPoolStoppedError during or after stop.
        """

    @abstractmethod
    async def stop(self) -> None:
        """Stop each worker and wait for each call of the pool.

        A call that runs a chunk, loads a model or waits for a worker raises WorkerPoolStoppedError.
        The pool runs no chunk after stop.
        """
