"""The contract suite of the WorkerPool interface (DESIGN, section 6.2.3).

The suite runs against ProcessWorkerPool with the fake engine provider, and against the fake of
fake_worker_pool.py with auto_complete. The fake is then a verified fake for the tests of the service.
"""

import asyncio
import functools
from collections.abc import Awaitable, Callable
from pathlib import Path

import numpy
import pytest

import fake_engine
import fake_worker_pool
from gustaw_audio_service.main.process_pool import ProcessWorkerPool
from gustaw_audio_service.main.worker_pool import WorkerPool
from gustaw_audio_service.shared import (
    Capabilities,
    ChunkResult,
    UnknownConfigurationError,
    WorkerPoolStoppedError,
)
from gustaw_audio_service.worker.engine import EngineFactory
from gustaw_audio_service.worker.process import WorkerSpec

IDS: tuple[str, str] = ("a-gpu", "b-npu")
type PoolFactory = Callable[[Path], tuple[WorkerPool, Capabilities]]


def _process_pool(tmp_path: Path) -> tuple[WorkerPool, Capabilities]:
    specs = []
    for configuration_id in IDS:
        state = tmp_path / configuration_id
        state.mkdir(parents=True)
        factory: EngineFactory = functools.partial(fake_engine.FakeEngine, state)
        specs.append(WorkerSpec(configuration_id, "fake", factory, state / "model", "GPU", state / "cache", True))
    return ProcessWorkerPool(specs, chunk_timeout_s=5.0, stop_grace_s=2.0), fake_engine.CAPABILITIES


def _fake_pool(tmp_path: Path) -> tuple[WorkerPool, Capabilities]:
    capabilities = fake_worker_pool.CAPABILITIES
    return fake_worker_pool.FakeWorkerPool({item: capabilities for item in IDS}, auto_complete=True), capabilities


FACTORIES: list[PoolFactory] = [_process_pool, _fake_pool]


def _run(pool: WorkerPool, body: Callable[[WorkerPool], Awaitable[None]]) -> None:
    async def main() -> None:
        await pool.start()
        try:
            await body(pool)
        finally:
            await pool.stop()

    asyncio.run(main())


@pytest.mark.parametrize("factory", FACTORIES, ids=["process", "fake"])
def test_ids_and_capabilities(tmp_path: Path, factory: PoolFactory) -> None:
    pool, capabilities = factory(tmp_path)
    assert tuple(pool.configuration_ids) == IDS
    assert pool.capabilities("a-gpu") == capabilities
    with pytest.raises(UnknownConfigurationError):
        pool.capabilities("unknown")


@pytest.mark.parametrize("factory", FACTORIES, ids=["process", "fake"])
def test_languages(tmp_path: Path, factory: PoolFactory) -> None:
    pool, _ = factory(tmp_path)
    assert fake_engine.LANGUAGES == fake_worker_pool.LANGUAGES
    assert pool.languages("b-npu") == fake_engine.LANGUAGES
    with pytest.raises(UnknownConfigurationError):
        pool.languages("unknown")


@pytest.mark.parametrize("factory", FACTORIES, ids=["process", "fake"])
def test_run_returns_a_result_in_arrival_order(tmp_path: Path, factory: PoolFactory) -> None:
    pool, _ = factory(tmp_path)
    ended: list[int] = []

    async def one(number: int) -> ChunkResult:
        result = await pool.run("a-gpu", fake_engine.chunk(fake_engine.OK, 1600), "pl", None)
        ended.append(number)
        return result

    async def body(pool: WorkerPool) -> None:
        results = await asyncio.gather(one(1), one(2), pool.run("b-npu", fake_engine.chunk(fake_engine.OK), None, None))
        for result in results:
            assert isinstance(result, ChunkResult)
            assert all(0.0 <= segment.start <= segment.end <= 0.1 + 1e-6 for segment in result.segments)
        assert results[0].language == "pl"
        assert ended == [1, 2]

    _run(pool, body)


@pytest.mark.parametrize("factory", FACTORIES, ids=["process", "fake"])
def test_run_rejects_an_unknown_configuration_and_bad_audio(tmp_path: Path, factory: PoolFactory) -> None:
    pool, _ = factory(tmp_path)

    async def body(pool: WorkerPool) -> None:
        with pytest.raises(UnknownConfigurationError):
            await pool.run("unknown", fake_engine.chunk(fake_engine.OK), None, None)
        with pytest.raises(ValueError):
            await pool.run("a-gpu", numpy.zeros(100, dtype=numpy.float64), None, None)
        with pytest.raises(ValueError):
            await pool.run("a-gpu", numpy.zeros(0, dtype=numpy.float32), None, None)

    _run(pool, body)


@pytest.mark.parametrize("factory", FACTORIES, ids=["process", "fake"])
def test_restart_then_run_and_run_after_stop(tmp_path: Path, factory: PoolFactory) -> None:
    pool, _ = factory(tmp_path)

    async def main() -> None:
        await pool.start()
        await pool.restart("a-gpu")
        assert isinstance(await pool.run("a-gpu", fake_engine.chunk(fake_engine.OK), None, None), ChunkResult)
        await pool.stop()
        with pytest.raises(WorkerPoolStoppedError):
            await pool.run("a-gpu", fake_engine.chunk(fake_engine.OK), None, None)

    asyncio.run(main())
