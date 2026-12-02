"""The worker process: one engine provider with one loaded model (DESIGN, sections 4 and 6.2.4).

The worker pool starts worker_main with the spawn start method of multiprocessing. The worker
loads the model and sends Ready or LoadFailed. Then it transcribes one chunk for each
TranscribeRequest. It ends at Shutdown or when the pipe closes.
"""
from __future__ import annotations

import os
import signal
from collections.abc import MutableMapping
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

from gustaw_audio_service.worker.engine import EngineFactory, EngineProvider
from gustaw_audio_service.worker.messages import (
    ChunkDone,
    ChunkError,
    FromWorker,
    LoadFailed,
    MessageError,
    Ready,
    Shutdown,
    describe_error,
    to_worker,
)

# The subfolders of the cache folder for the compile caches (DESIGN, section 9.1).
OPENVINO_CACHE_FOLDER: str = "openvino_cache"
NEO_CACHE_FOLDER: str = "neo_compiler_cache"
# The environment variable of the compiler cache of the Intel GPU driver.
NEO_CACHE_ENV: str = "NEO_CACHE_DIR"

# The exit codes of the worker process.
EXIT_OK: int = 0
EXIT_LOAD_FAILED: int = 1
EXIT_PROTOCOL_ERROR: int = 2


@dataclass(frozen=True)
class WorkerSpec:
    """The worker of one worker configuration. The spawn start method pickles it."""

    configuration_id: str
    engine: str
    factory: EngineFactory
    model_dir: Path
    backend: str
    # The cache folder of the service: the parent folder of the models folder.
    cache_dir: Path
    # RUNTIME_LAYER_CACHING of the configuration: the OpenVINO model cache (CACHE_DIR) is on.
    runtime_layer_caching: bool


def prepare_caches(
    cache_dir: Path, runtime_layer_caching: bool, environ: MutableMapping[str, str] = os.environ
) -> Path | None:
    """Make the cache folders, and set NEO_CACHE_ENV if it is not set.

    Return the OpenVINO cache folder, or None if runtime_layer_caching is false. Then make no
    OpenVINO cache folder. runtime_layer_caching has no effect on NEO_CACHE_ENV.
    """
    if not environ.get(NEO_CACHE_ENV):
        neo_cache = cache_dir / NEO_CACHE_FOLDER
        neo_cache.mkdir(parents=True, exist_ok=True)
        environ[NEO_CACHE_ENV] = str(neo_cache)
    if not runtime_layer_caching:
        return None
    openvino_cache = cache_dir / OPENVINO_CACHE_FOLDER
    openvino_cache.mkdir(parents=True, exist_ok=True)
    return openvino_cache


def _load(spec: WorkerSpec) -> EngineProvider:
    openvino_cache = prepare_caches(spec.cache_dir, spec.runtime_layer_caching)
    provider = spec.factory()
    provider.load(spec.model_dir, spec.backend, openvino_cache)
    return provider


def serve(provider: EngineProvider, connection: Connection[FromWorker, object]) -> int:
    """Transcribe each chunk of the pipe. Return the exit code."""
    while True:
        try:
            value: object = connection.recv()
        except (EOFError, OSError):
            return EXIT_OK
        try:
            message = to_worker(value)
        except MessageError:
            return EXIT_PROTOCOL_ERROR
        if isinstance(message, Shutdown):
            return EXIT_OK
        try:
            result = provider.transcribe(message.audio, message.language, message.prompt)
        except Exception as error:
            reply: FromWorker = ChunkError(chunk_id=message.chunk_id, error=describe_error(error))
        else:
            reply = ChunkDone(chunk_id=message.chunk_id, result=result)
        try:
            connection.send(reply)
        except OSError:
            return EXIT_OK


def worker_main(spec: WorkerSpec, connection: Connection[FromWorker, object]) -> None:
    """The entry point of the worker process. The exit code is EXIT_LOAD_FAILED after a failed load."""
    # The main process stops the workers. A Ctrl+C in a terminal reaches the whole process group.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        try:
            provider = _load(spec)
        except Exception as error:
            connection.send(LoadFailed(error=describe_error(error)))
            raise SystemExit(EXIT_LOAD_FAILED) from error
        connection.send(Ready())
        code = serve(provider, connection)
    finally:
        connection.close()
    raise SystemExit(code)
