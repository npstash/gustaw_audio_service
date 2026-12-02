"""Tests of the worker pool with real worker processes and the fake engine provider."""

import asyncio
import dataclasses
import functools
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import numpy
import pytest

import fake_engine
from gustaw_audio_service.config import load_config
from gustaw_audio_service.main.process_pool import ProcessWorkerPool, worker_specs
from gustaw_audio_service.shared import (
    ChunkFailedError,
    FailureReason,
    UnknownConfigurationError,
    WorkerLoadError,
    WorkerPoolStoppedError,
)
from gustaw_audio_service.worker.engine import EngineFactory
from gustaw_audio_service.worker.process import OPENVINO_CACHE_FOLDER, WorkerSpec
from gustaw_audio_service.worker.registry import UnknownEngineError
from gustaw_audio_service.worker.whisper import WhisperProvider

CHUNK_TIMEOUT_S: float = 2.0
STOP_GRACE_S: float = 2.0


def _spec(
    state_dir: Path,
    configuration_id: str = "fake-gpu",
    fail_load_from: int | None = None,
    slow_load_from: int | None = None,
    load_s: float = fake_engine.SLOW_S,
    runtime_layer_caching: bool = True,
) -> WorkerSpec:
    state_dir.mkdir(parents=True, exist_ok=True)
    factory: EngineFactory = functools.partial(
        fake_engine.FakeEngine, state_dir, fail_load_from, slow_load_from, load_s
    )
    return WorkerSpec(
        configuration_id=configuration_id,
        engine="fake",
        factory=factory,
        model_dir=state_dir / "model",
        backend="GPU",
        cache_dir=state_dir / "cache",
        runtime_layer_caching=runtime_layer_caching,
    )


def _pool(*specs: WorkerSpec, chunk_timeout_s: float = CHUNK_TIMEOUT_S) -> ProcessWorkerPool:
    return ProcessWorkerPool(specs, chunk_timeout_s=chunk_timeout_s, stop_grace_s=STOP_GRACE_S)


def _with_started(pool: ProcessWorkerPool, body: Callable[[ProcessWorkerPool], Awaitable[None]]) -> None:
    """Start the pool, run the body in the event loop, then stop the pool."""

    async def main() -> None:
        await pool.start()
        try:
            await body(pool)
        finally:
            await pool.stop()

    asyncio.run(main())


def test_start_waits_until_each_worker_is_ready(tmp_path: Path) -> None:
    pool = _pool(_spec(tmp_path / "a", "a-gpu"), _spec(tmp_path / "b", "b-gpu"))
    assert pool.configuration_ids == ("a-gpu", "b-gpu")
    assert pool.capabilities("a-gpu") == fake_engine.CAPABILITIES

    async def body(pool: ProcessWorkerPool) -> None:
        assert pool.is_running("a-gpu") and pool.is_running("b-gpu")
        assert len(fake_engine.loads(tmp_path / "a")) == 1
        assert len(fake_engine.loads(tmp_path / "b")) == 1

    _with_started(pool, body)
    assert not pool.is_running("a-gpu") and not pool.is_running("b-gpu")


def test_failed_load_at_start_raises_and_stops_each_worker(tmp_path: Path) -> None:
    pool = _pool(_spec(tmp_path / "a", "a-gpu"), _spec(tmp_path / "b", "b-gpu", fail_load_from=1))

    async def main() -> None:
        with pytest.raises(WorkerLoadError) as caught:
            await pool.start()
        assert caught.value.configuration_id == "b-gpu"
        assert "fake load failure 1" in caught.value.detail
        assert not pool.is_running("a-gpu") and not pool.is_running("b-gpu")
        with pytest.raises(WorkerPoolStoppedError):
            await pool.run("a-gpu", fake_engine.chunk(fake_engine.OK), None, None)

    asyncio.run(main())


def test_run_returns_the_chunk_result(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        result = await pool.run("fake-gpu", fake_engine.chunk(fake_engine.OK), "pl", "Gustaw")
        assert result.text == "samples 1600 prompt Gustaw"
        assert result.language == "pl"
        assert result.segments[0].end == pytest.approx(0.1)

    _with_started(_pool(_spec(tmp_path)), body)


def test_run_keeps_the_event_loop_free(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        ticks = 0

        async def tick() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.05)
                ticks += 1

        ticker = asyncio.create_task(tick())
        await pool.run("fake-gpu", fake_engine.chunk(fake_engine.SLOW), None, None)
        ticker.cancel()
        assert ticks >= 10

    _with_started(_pool(_spec(tmp_path)), body)


@pytest.mark.parametrize("behaviour", [fake_engine.EXIT_ONCE, fake_engine.HANG_ONCE], ids=["exit", "timeout"])
def test_a_failed_chunk_runs_again_on_a_new_worker(tmp_path: Path, behaviour: float) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        result = await pool.run("fake-gpu", fake_engine.chunk(behaviour), None, None)
        assert result.text.startswith("samples")
        assert len(fake_engine.loads(tmp_path)) == 2
        assert pool.is_running("fake-gpu")

    _with_started(_pool(_spec(tmp_path)), body)


@pytest.mark.parametrize(
    ("behaviour", "reason"),
    [
        (fake_engine.ERROR, FailureReason.ERROR),
        (fake_engine.EXIT, FailureReason.EXIT),
        (fake_engine.HANG, FailureReason.TIMEOUT),
    ],
    ids=["error", "exit", "timeout"],
)
def test_a_second_failure_raises_chunk_failed(tmp_path: Path, behaviour: float, reason: FailureReason) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        started = time.monotonic()
        with pytest.raises(ChunkFailedError) as caught:
            await pool.run("fake-gpu", fake_engine.chunk(behaviour), None, None)
        assert (caught.value.reason, caught.value.attempts) == (reason, 2)
        if reason is FailureReason.TIMEOUT:
            assert time.monotonic() - started >= 2 * CHUNK_TIMEOUT_S
        if reason is FailureReason.EXIT:
            assert f"exit code {fake_engine.EXIT_CODE}" in caught.value.detail
        # The pool stopped the second worker. The next chunk starts a new one.
        assert not pool.is_running("fake-gpu")
        result = await pool.run("fake-gpu", fake_engine.chunk(fake_engine.OK), None, None)
        assert result.text.startswith("samples")
        assert len(fake_engine.loads(tmp_path)) == 3

    _with_started(_pool(_spec(tmp_path)), body)


def test_a_failed_load_at_a_restart_fails_the_chunk_and_the_next_chunk_tries_again(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        with pytest.raises(ChunkFailedError) as caught:
            await pool.run("fake-gpu", fake_engine.chunk(fake_engine.EXIT), None, None)
        assert (caught.value.reason, caught.value.attempts) == (FailureReason.LOAD_FAILED, 1)
        assert "fake load failure 2" in caught.value.detail
        with pytest.raises(ChunkFailedError) as again:
            await pool.run("fake-gpu", fake_engine.chunk(fake_engine.OK), None, None)
        assert (again.value.reason, again.value.attempts) == (FailureReason.LOAD_FAILED, 0)
        assert len(fake_engine.loads(tmp_path)) == 3

    _with_started(_pool(_spec(tmp_path, fail_load_from=2)), body)


def test_restart_starts_a_new_worker(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        await pool.restart("fake-gpu")
        assert len(fake_engine.loads(tmp_path)) == 2
        result = await pool.run("fake-gpu", fake_engine.chunk(fake_engine.OK), None, None)
        assert result.text.startswith("samples")

    _with_started(_pool(_spec(tmp_path)), body)


def test_a_restart_keeps_the_openvino_cache_off(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        await pool.restart("fake-gpu")
        loads = fake_engine.loads(tmp_path)
        assert len(loads) == 2
        # The third part of each load line is the OpenVINO cache folder: empty for none.
        assert [line.split("|")[2] for line in loads] == ["", ""]
        assert not (tmp_path / "cache" / OPENVINO_CACHE_FOLDER).exists()

    _with_started(_pool(_spec(tmp_path, runtime_layer_caching=False)), body)


def test_restart_with_a_failed_load_raises(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        with pytest.raises(WorkerLoadError):
            await pool.restart("fake-gpu")
        assert not pool.is_running("fake-gpu")

    _with_started(_pool(_spec(tmp_path, fail_load_from=2)), body)


def test_a_cancelled_call_lets_the_chunk_finish(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        call = asyncio.create_task(pool.run("fake-gpu", fake_engine.chunk(fake_engine.SLOW), None, None))
        await asyncio.sleep(0.3)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        # The next chunk waits for the slow chunk on the same worker. No worker was stopped.
        started = time.monotonic()
        await pool.run("fake-gpu", fake_engine.chunk(fake_engine.OK), None, None)
        assert time.monotonic() - started >= 0.4
        assert len(fake_engine.loads(tmp_path)) == 1

    _with_started(_pool(_spec(tmp_path)), body)


def test_a_cancelled_call_does_not_run_again(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        call = asyncio.create_task(pool.run("fake-gpu", fake_engine.chunk(fake_engine.HANG), None, None))
        await asyncio.sleep(0.3)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        await pool.run("fake-gpu", fake_engine.chunk(fake_engine.OK), None, None)
        # One load at the start, one for the next chunk after the timeout: no retry of the hung chunk.
        assert len(fake_engine.loads(tmp_path)) == 2

    _with_started(_pool(_spec(tmp_path)), body)


def test_stop_ends_a_running_chunk(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        call = asyncio.create_task(pool.run("fake-gpu", fake_engine.chunk(fake_engine.HANG), None, None))
        await asyncio.sleep(0.3)
        started = time.monotonic()
        await pool.stop()
        with pytest.raises(WorkerPoolStoppedError):
            await call
        assert time.monotonic() - started < CHUNK_TIMEOUT_S
        assert not pool.is_running("fake-gpu")

    _with_started(_pool(_spec(tmp_path), chunk_timeout_s=30.0), body)


def test_stop_fails_a_running_call_and_a_waiting_call(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        running = asyncio.create_task(pool.run("fake-gpu", fake_engine.chunk(fake_engine.HANG), None, None))
        waiting = asyncio.create_task(pool.run("fake-gpu", fake_engine.chunk(fake_engine.OK), None, None))
        await asyncio.sleep(0.3)
        started = time.monotonic()
        await pool.stop()
        for call in (running, waiting):
            with pytest.raises(WorkerPoolStoppedError):
                await call
        assert time.monotonic() - started < CHUNK_TIMEOUT_S
        # The waiting chunk did not start a worker.
        assert len(fake_engine.loads(tmp_path)) == 1

    _with_started(_pool(_spec(tmp_path), chunk_timeout_s=30.0), body)


def test_stop_during_a_load_raises_pool_stopped(tmp_path: Path) -> None:
    pool = _pool(_spec(tmp_path, slow_load_from=1, load_s=fake_engine.HANG_S))

    async def main() -> None:
        starting = asyncio.create_task(pool.start())
        await asyncio.sleep(0.5)
        started = time.monotonic()
        await pool.stop()
        with pytest.raises(WorkerPoolStoppedError):
            await starting
        assert time.monotonic() - started < CHUNK_TIMEOUT_S
        assert not pool.is_running("fake-gpu")

    asyncio.run(main())


def test_a_cancelled_restart_still_replaces_the_worker(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        restart = asyncio.create_task(pool.restart("fake-gpu"))
        await asyncio.sleep(0.3)
        restart.cancel()
        with pytest.raises(asyncio.CancelledError):
            await restart
        # The chunk waits for the load of the new worker and runs on it with no failure.
        result = await pool.run("fake-gpu", fake_engine.chunk(fake_engine.OK), None, None)
        assert result.text.startswith("samples")
        assert len(fake_engine.loads(tmp_path)) == 2

    _with_started(_pool(_spec(tmp_path, slow_load_from=2)), body)


def test_run_rejects_an_unknown_configuration_and_bad_audio(tmp_path: Path) -> None:
    async def body(pool: ProcessWorkerPool) -> None:
        with pytest.raises(UnknownConfigurationError):
            await pool.run("unknown", fake_engine.chunk(fake_engine.OK), None, None)
        with pytest.raises(ValueError):
            await pool.run("fake-gpu", numpy.zeros(4, dtype=numpy.float64), None, None)

    _with_started(_pool(_spec(tmp_path)), body)
    with pytest.raises(UnknownConfigurationError):
        _pool(_spec(tmp_path)).capabilities("unknown")


def test_two_workers_for_one_configuration_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _pool(_spec(tmp_path / "a"), _spec(tmp_path / "b"))


def test_worker_specs_have_one_worker_for_each_worker_configuration(tmp_path: Path) -> None:
    config = load_config()
    specs = worker_specs(config, tmp_path / "models")
    workers = [item.id for item in config.configurations.values() if item.is_worker]
    assert [spec.configuration_id for spec in specs] == workers
    assert len(workers) == 4
    turbo = specs[0]
    assert (turbo.engine, turbo.backend, turbo.factory) == ("whisper", "GPU", WhisperProvider)
    assert turbo.model_dir == tmp_path / "models" / "whisper-large-v3-turbo"
    assert turbo.cache_dir == tmp_path
    # parakeet-gpu has its own value false; the others use workers.runtime_layer_caching (true).
    assert {spec.configuration_id: spec.runtime_layer_caching for spec in specs} == {
        "whisper-turbo-gpu": True,
        "whisper-large-v3-gpu": True,
        "parakeet-gpu": False,
        "parakeet-npu": True,
    }


def test_worker_specs_skip_a_configuration_with_an_open_part_and_reject_an_unknown_engine(tmp_path: Path) -> None:
    config = load_config()
    first = next(iter(config.configurations.values()))
    without_backend = {**config.configurations, first.id: dataclasses.replace(first, backend=None)}
    specs = worker_specs(dataclasses.replace(config, configurations=without_backend), tmp_path, tmp_path)
    assert first.id not in [spec.configuration_id for spec in specs]
    with pytest.raises(UnknownEngineError):
        worker_specs(config, tmp_path, tmp_path, registry={})
