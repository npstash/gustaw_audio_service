"""Tests of the worker loop in a real process of the spawn start method, with the fake engine provider."""

import functools
import multiprocessing
from collections.abc import Iterator
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from pathlib import Path

import pytest

import fake_engine
from gustaw_audio_service.worker.messages import (
    ChunkDone,
    ChunkError,
    FromWorker,
    LoadFailed,
    Ready,
    Shutdown,
    ToWorker,
    TranscribeRequest,
    from_worker,
)
from gustaw_audio_service.worker.process import (
    EXIT_LOAD_FAILED,
    EXIT_OK,
    NEO_CACHE_ENV,
    NEO_CACHE_FOLDER,
    OPENVINO_CACHE_FOLDER,
    WorkerSpec,
    prepare_caches,
    worker_main,
)

TIMEOUT_S: float = 30.0


class Worker:
    """One worker process with its end of the pipe."""

    def __init__(self, spec: WorkerSpec) -> None:
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        self.connection: Connection[ToWorker, object] = parent
        self.process: SpawnProcess = context.Process(target=worker_main, args=(spec, child), daemon=True)
        self.process.start()
        child.close()

    def receive(self) -> FromWorker:
        assert self.connection.poll(TIMEOUT_S), "no message from the worker"
        value: object = self.connection.recv()
        return from_worker(value)

    def exit_code(self) -> int | None:
        self.process.join(TIMEOUT_S)
        return self.process.exitcode

    def close(self) -> None:
        if self.process.is_alive():
            self.process.kill()
        self.process.join(TIMEOUT_S)
        self.connection.close()


def _spec(tmp_path: Path, fail_load_from: int | None = None, runtime_layer_caching: bool = True) -> WorkerSpec:
    return WorkerSpec(
        configuration_id="fake-gpu",
        engine="fake",
        factory=functools.partial(fake_engine.FakeEngine, tmp_path, fail_load_from),
        model_dir=tmp_path / "models" / "fake-model",
        backend="GPU",
        cache_dir=tmp_path / "cache",
        runtime_layer_caching=runtime_layer_caching,
    )


@pytest.fixture
def worker(tmp_path: Path) -> Iterator[Worker]:
    item = Worker(_spec(tmp_path))
    yield item
    item.close()


def _request(chunk_id: int, behaviour: float) -> TranscribeRequest:
    return TranscribeRequest(chunk_id=chunk_id, audio=fake_engine.chunk(behaviour), language=None, prompt="Gustaw")


def test_worker_loads_then_reports_ready(worker: Worker, tmp_path: Path) -> None:
    assert worker.receive() == Ready()
    cache = tmp_path / "cache"
    assert fake_engine.loads(tmp_path) == [
        f"{tmp_path / 'models' / 'fake-model'}|GPU|{cache / OPENVINO_CACHE_FOLDER}|{cache / NEO_CACHE_FOLDER}"
    ]
    assert (cache / OPENVINO_CACHE_FOLDER).is_dir()
    assert (cache / NEO_CACHE_FOLDER).is_dir()


def test_worker_with_the_openvino_cache_off_loads_with_no_cache_folder(tmp_path: Path) -> None:
    item = Worker(_spec(tmp_path, runtime_layer_caching=False))
    try:
        assert item.receive() == Ready()
        cache = tmp_path / "cache"
        assert fake_engine.loads(tmp_path) == [f"{tmp_path / 'models' / 'fake-model'}|GPU||{cache / NEO_CACHE_FOLDER}"]
        assert not (cache / OPENVINO_CACHE_FOLDER).exists()
        assert (cache / NEO_CACHE_FOLDER).is_dir()
    finally:
        item.close()


def test_worker_transcribes_each_chunk(worker: Worker) -> None:
    assert worker.receive() == Ready()
    for chunk_id in (1, 2):
        worker.connection.send(_request(chunk_id, fake_engine.OK))
        reply = worker.receive()
        assert isinstance(reply, ChunkDone)
        assert reply.chunk_id == chunk_id
        assert reply.result.text == "samples 1600 prompt Gustaw"
        assert reply.result.language == "en"


def test_worker_reports_an_error_and_continues(worker: Worker) -> None:
    assert worker.receive() == Ready()
    worker.connection.send(_request(1, fake_engine.ERROR))
    reply = worker.receive()
    assert reply == ChunkError(chunk_id=1, error="RuntimeError: fake transcribe failure")
    worker.connection.send(_request(2, fake_engine.OK))
    assert isinstance(worker.receive(), ChunkDone)


def test_worker_that_ends_closes_the_pipe(worker: Worker) -> None:
    assert worker.receive() == Ready()
    worker.connection.send(_request(1, fake_engine.EXIT))
    with pytest.raises(EOFError):
        worker.receive()
    assert worker.exit_code() == fake_engine.EXIT_CODE


def test_worker_ends_at_shutdown(worker: Worker) -> None:
    assert worker.receive() == Ready()
    worker.connection.send(Shutdown())
    assert worker.exit_code() == EXIT_OK


def test_worker_ends_when_the_pipe_closes(worker: Worker) -> None:
    assert worker.receive() == Ready()
    worker.connection.close()
    assert worker.exit_code() == EXIT_OK


def test_failed_load_reports_and_ends(tmp_path: Path) -> None:
    item = Worker(_spec(tmp_path, fail_load_from=1))
    try:
        assert item.receive() == LoadFailed(error="RuntimeError: fake load failure 1")
        assert item.exit_code() == EXIT_LOAD_FAILED
    finally:
        item.close()


def test_prepare_caches_keeps_a_set_neo_cache_dir(tmp_path: Path) -> None:
    environ = {NEO_CACHE_ENV: "/elsewhere"}
    assert prepare_caches(tmp_path, True, environ) == tmp_path / OPENVINO_CACHE_FOLDER
    assert environ[NEO_CACHE_ENV] == "/elsewhere"
    assert not (tmp_path / NEO_CACHE_FOLDER).exists()
    empty: dict[str, str] = {}
    prepare_caches(tmp_path, True, empty)
    assert empty[NEO_CACHE_ENV] == str(tmp_path / NEO_CACHE_FOLDER)


def test_prepare_caches_with_the_openvino_cache_off_sets_only_neo_cache_dir(tmp_path: Path) -> None:
    empty: dict[str, str] = {}
    assert prepare_caches(tmp_path, False, empty) is None
    assert not (tmp_path / OPENVINO_CACHE_FOLDER).exists()
    assert empty[NEO_CACHE_ENV] == str(tmp_path / NEO_CACHE_FOLDER)
    assert (tmp_path / NEO_CACHE_FOLDER).is_dir()
