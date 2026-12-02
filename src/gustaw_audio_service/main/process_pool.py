"""The worker pool with one worker process for each worker configuration (DESIGN, section 6.2.3).

Each worker is a process of the spawn start method with one pipe. The blocking calls on the pipe
and on the process run in threads of the event loop: the loop does not wait for them.
"""
from __future__ import annotations

import asyncio
import itertools
import multiprocessing
from collections.abc import Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from pathlib import Path

from gustaw_audio_service.config import Config
from gustaw_audio_service.download import model_dir
from gustaw_audio_service.main.worker_pool import WorkerPool
from gustaw_audio_service.shared import (
    Audio,
    Capabilities,
    ChunkFailedError,
    ChunkResult,
    FailureReason,
    UnknownConfigurationError,
    WorkerLoadError,
    WorkerPoolStoppedError,
    check_audio,
)
from gustaw_audio_service.worker.engine import EngineFactory
from gustaw_audio_service.worker.messages import (
    ChunkDone,
    ChunkError,
    FromWorker,
    LoadFailed,
    MessageError,
    Ready,
    Shutdown,
    ToWorker,
    TranscribeRequest,
    describe_error,
    from_worker,
)
from gustaw_audio_service.worker.process import WorkerSpec, worker_main
from gustaw_audio_service.worker.registry import ENGINE_PROVIDERS, engine_factory

# A chunk runs at most this number of times: the first run and one retry on a new worker.
CHUNK_ATTEMPTS: int = 2
# WORKER_STOP_GRACE (DESIGN, section 12): the time for a worker to end after Shutdown, then after SIGTERM.
WORKER_STOP_GRACE_S: float = 5.0


def worker_specs(
    config: Config,
    models_root: Path,
    cache_root: Path | None = None,
    registry: Mapping[str, EngineFactory] = ENGINE_PROVIDERS,
) -> list[WorkerSpec]:
    """Return one worker for each worker configuration, in the order of the configuration file.

    cache_root is the cache folder of the service for the compile caches. The default is the
    parent folder of models_root. Each worker gets RUNTIME_LAYER_CACHING of its configuration.
    Raise UnknownEngineError for an engine with no provider.
    """
    cache_dir = models_root.parent if cache_root is None else cache_root
    specs: list[WorkerSpec] = []
    for item in config.configurations.values():
        # A configuration with an open part has no worker.
        if item.engine is None or item.model is None or item.backend is None:
            continue
        specs.append(
            WorkerSpec(
                configuration_id=item.id,
                engine=item.engine,
                factory=engine_factory(item.engine, registry),
                model_dir=model_dir(models_root, config.models[item.model]),
                backend=item.backend,
                cache_dir=cache_dir,
                runtime_layer_caching=config.workers.caching(item),
            )
        )
    return specs


@dataclass(frozen=True)
class _Failure:
    """One failed run of a chunk."""

    reason: FailureReason
    detail: str


@dataclass(frozen=True)
class _Chunk:
    audio: Audio = field(repr=False)
    language: str | None
    prompt: str | None


@dataclass
class _Call:
    """The state of one call of run."""

    cancelled: bool = False


@dataclass
class _Worker:
    spec: WorkerSpec
    capabilities: Capabilities
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    process: SpawnProcess | None = None
    connection: Connection[ToWorker, object] | None = None


def _receive(connection: Connection[ToWorker, object], timeout: float | None) -> FromWorker | None:
    """Wait for one message. Return None after the timeout.

    Raise EOFError or OSError if the worker ended, and MessageError for an object that is not a
    message from a worker or that does not unpickle.
    """
    if not connection.poll(timeout):
        return None
    try:
        value: object = connection.recv()
    except (EOFError, OSError):
        raise
    except Exception as error:
        raise MessageError(f"the message did not unpickle: {describe_error(error)}") from error
    return from_worker(value)


def _stop_process(process: SpawnProcess, grace_s: float, graceful: bool) -> int | None:
    """Wait for the end of the process, else stop it. Return its exit code."""
    if graceful:
        process.join(grace_s)
    if process.is_alive():
        process.terminate()
        process.join(grace_s)
    if process.is_alive():
        process.kill()
        process.join()
    code = process.exitcode
    process.close()
    return code


def _consume_result(task: asyncio.Task[object]) -> None:
    """Retrieve the error of a task whose caller was cancelled, so that asyncio does not log it."""
    if not task.cancelled():
        task.exception()


class ProcessWorkerPool(WorkerPool):
    """The worker pool with worker processes. CHUNK_TIMEOUT is chunk_timeout_s."""

    def __init__(
        self,
        specs: Sequence[WorkerSpec],
        chunk_timeout_s: float,
        stop_grace_s: float = WORKER_STOP_GRACE_S,
    ) -> None:
        self._workers: dict[str, _Worker] = {}
        for spec in specs:
            if spec.configuration_id in self._workers:
                raise ValueError(f"two workers for the configuration {spec.configuration_id!r}")
            self._workers[spec.configuration_id] = _Worker(spec=spec, capabilities=spec.factory().capabilities)
        # The languages of each configuration. The first call of languages reads them from the model folder.
        self._languages: dict[str, frozenset[str] | None] = {}
        self._chunk_timeout_s = chunk_timeout_s
        self._stop_grace_s = stop_grace_s
        self._chunk_ids = itertools.count(1)
        self._stopped = False
        # The tasks of the calls. The pool holds them: a cancelled caller does not stop its task.
        self._tasks: set[asyncio.Task[object]] = set()

    @property
    def configuration_ids(self) -> Sequence[str]:
        return tuple(self._workers)

    def _worker(self, configuration_id: str) -> _Worker:
        worker = self._workers.get(configuration_id)
        if worker is None:
            raise UnknownConfigurationError(configuration_id)
        return worker

    def capabilities(self, configuration_id: str) -> Capabilities:
        return self._worker(configuration_id).capabilities

    def languages(self, configuration_id: str) -> frozenset[str] | None:
        worker = self._worker(configuration_id)
        if configuration_id not in self._languages:
            # A new provider that is not loaded: it reads only the files of the model folder.
            self._languages[configuration_id] = worker.spec.factory().languages(worker.spec.model_dir)
        return self._languages[configuration_id]

    def is_running(self, configuration_id: str) -> bool:
        """Return True if the worker of the configuration has a process."""
        return self._worker(configuration_id).process is not None

    async def _shielded[T](self, coroutine: Coroutine[object, object, T]) -> T:
        """Run the coroutine in a task of the pool. A cancelled caller does not cancel the task."""
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(_consume_result)
            raise

    async def start(self) -> None:
        # A cancelled start does not leave a worker between its start and its Ready. Call stop after it.
        await self._shielded(self._start())

    async def _start(self) -> None:
        # One worker after the other: the load of a model needs much memory for a short time.
        try:
            for worker in self._workers.values():
                async with worker.lock:
                    if self._stopped:
                        raise WorkerPoolStoppedError()
                    if worker.process is None:
                        await self._launch(worker)
                # Read the languages now: the model folder exists, and the api needs them for the first request.
                await asyncio.to_thread(self.languages, worker.spec.configuration_id)
        except BaseException:
            await self.stop()
            raise

    async def _launch(self, worker: _Worker) -> None:
        """Start the process of the worker and wait for Ready. Hold the lock.

        Raise WorkerLoadError, or WorkerPoolStoppedError if stop ends the load.
        """
        spec = worker.spec
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        process = context.Process(
            target=worker_main, args=(spec, child), name=f"worker-{spec.configuration_id}", daemon=True
        )
        try:
            await asyncio.to_thread(process.start)
        except Exception as error:
            parent.close()
            raise WorkerLoadError(spec.configuration_id, f"the process did not start: {describe_error(error)}") from error
        finally:
            # The worker holds the other end. The pipe then gives EOFError when the worker ends.
            child.close()
        worker.process = process
        worker.connection = parent
        if self._stopped:
            # stop did not see this process: it started in the thread.
            await self._end(worker, graceful=False)
            raise WorkerPoolStoppedError()
        load_failed = False
        try:
            message = await asyncio.to_thread(_receive, parent, None)
        except (EOFError, OSError):
            detail = "the worker ended before it was ready"
        except MessageError as error:
            detail = str(error)
        else:
            if isinstance(message, Ready):
                return
            load_failed = isinstance(message, LoadFailed)
            detail = message.error if isinstance(message, LoadFailed) else f"unexpected message {type(message).__name__}"
        # After LoadFailed the worker ends with its own exit code: wait for it before SIGTERM.
        code = await self._end(worker, graceful=load_failed)
        if self._stopped:
            raise WorkerPoolStoppedError()
        raise WorkerLoadError(spec.configuration_id, f"{detail} (exit code {code})")

    async def _end(self, worker: _Worker, graceful: bool) -> int | None:
        """Stop the process of the worker and close its pipe. Return the exit code. Hold the lock."""
        process, connection = worker.process, worker.connection
        worker.process = None
        worker.connection = None
        code: int | None = None
        if process is not None:
            if graceful and connection is not None:
                try:
                    await asyncio.to_thread(connection.send, Shutdown())
                except OSError:
                    pass
            code = await asyncio.to_thread(_stop_process, process, self._stop_grace_s, graceful)
        if connection is not None:
            connection.close()
        return code

    async def run(self, configuration_id: str, audio: Audio, language: str | None, prompt: str | None) -> ChunkResult:
        worker = self._worker(configuration_id)
        check_audio(audio)
        if self._stopped:
            raise WorkerPoolStoppedError()
        call = _Call()
        try:
            # The shield keeps the chunk on the worker if the caller is cancelled.
            return await self._shielded(self._run_with_retry(worker, _Chunk(audio, language, prompt), call))
        except asyncio.CancelledError:
            call.cancelled = True
            raise

    async def _run_with_retry(self, worker: _Worker, chunk: _Chunk, call: _Call) -> ChunkResult:
        configuration_id = worker.spec.configuration_id
        async with worker.lock:
            attempts = 0
            while True:
                if self._stopped:
                    raise WorkerPoolStoppedError()
                if worker.process is None:
                    try:
                        await self._launch(worker)
                    except WorkerLoadError as error:
                        raise ChunkFailedError(
                            configuration_id, FailureReason.LOAD_FAILED, error.detail, attempts
                        ) from error
                attempts += 1
                outcome = await self._attempt(worker, chunk)
                if isinstance(outcome, ChunkResult):
                    return outcome
                code = await self._end(worker, graceful=False)
                if self._stopped:
                    raise WorkerPoolStoppedError()
                if attempts >= CHUNK_ATTEMPTS or call.cancelled:
                    detail = outcome.detail
                    if outcome.reason is FailureReason.EXIT:
                        detail = f"{detail} (exit code {code})"
                    raise ChunkFailedError(configuration_id, outcome.reason, detail, attempts)

    async def _attempt(self, worker: _Worker, chunk: _Chunk) -> ChunkResult | _Failure:
        """Run the chunk one time on the worker. Hold the lock."""
        connection = worker.connection
        if connection is None:
            return _Failure(FailureReason.EXIT, "the worker has no pipe")
        request = TranscribeRequest(
            chunk_id=next(self._chunk_ids), audio=chunk.audio, language=chunk.language, prompt=chunk.prompt
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._chunk_timeout_s
        try:
            await asyncio.to_thread(connection.send, request)
        except OSError as error:
            return _Failure(FailureReason.EXIT, f"the worker ended: {describe_error(error)}")
        remaining = deadline - loop.time()
        if remaining <= 0:
            return _Failure(FailureReason.TIMEOUT, f"no result in {self._chunk_timeout_s} s")
        try:
            message = await asyncio.to_thread(_receive, connection, remaining)
        except (EOFError, OSError):
            return _Failure(FailureReason.EXIT, "the worker ended")
        except MessageError as error:
            return _Failure(FailureReason.ERROR, str(error))
        if message is None:
            return _Failure(FailureReason.TIMEOUT, f"no result in {self._chunk_timeout_s} s")
        if isinstance(message, ChunkDone) and message.chunk_id == request.chunk_id:
            return message.result
        if isinstance(message, ChunkError) and message.chunk_id == request.chunk_id:
            return _Failure(FailureReason.ERROR, message.error)
        return _Failure(FailureReason.ERROR, f"unexpected message {type(message).__name__}")

    async def restart(self, configuration_id: str) -> None:
        worker = self._worker(configuration_id)
        # A cancelled restart does not leave a worker between its start and its Ready.
        await self._shielded(self._restart(worker))

    async def _restart(self, worker: _Worker) -> None:
        async with worker.lock:
            if self._stopped:
                raise WorkerPoolStoppedError()
            await self._end(worker, graceful=True)
            await self._launch(worker)

    async def stop(self) -> None:
        self._stopped = True
        # Kill the process of a worker with a chunk first: its call of run then ends and frees the lock.
        for worker in self._workers.values():
            process = worker.process
            if worker.lock.locked() and process is not None:
                process.kill()
        for worker in self._workers.values():
            async with worker.lock:
                await self._end(worker, graceful=True)
        # Each call that waits for a lock now raises WorkerPoolStoppedError. Wait for these calls.
        # start calls stop in its own task: do not wait for that task.
        current = asyncio.current_task()
        pending = [task for task in self._tasks if task is not current]
        if pending:
            await asyncio.wait(pending)

