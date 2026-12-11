"""Component tests of the start and the stop of the service (DESIGN, sections 4 and 6.1.6, "serve").

serve runs with the fake worker pool, the fake decoder and splitter, and a real HTTP server on a
free port of 127.0.0.1.
"""

import asyncio
import dataclasses
from collections.abc import Sequence
from pathlib import Path

import aiohttp
import pytest

from fake_pipeline import FakeDecoder, FakeSplitter, upload
from fake_vad import FakeVad
from fake_worker_pool import CAPABILITIES, FakeWorkerPool
from gustaw_audio_service.config import Config, EngineConfig, ModelSource, ServerConfig, load_config
from gustaw_audio_service.main.merger import OverlapMerger
from gustaw_audio_service.main.server import EXIT_FAILURE, EXIT_OK, Components, serve
from gustaw_audio_service.shared import WorkerLoadError

TEST_TIMEOUT_S: float = 10.0
A_GPU: str = "a-gpu"
A2_GPU: str = "a2-gpu"


class FailingPool(FakeWorkerPool):
    """A pool whose start fails like a model that does not load."""

    async def start(self) -> None:
        self.stopped = True
        raise WorkerLoadError(A_GPU, "fake load failure")


def _config() -> Config:
    """Return the default file with port 0 and only the two workers of the fake worker pool.

    Port 0: the system selects a free port.
    """
    base = load_config()
    configurations = {
        A_GPU: EngineConfig(A_GPU, "engine-a", "model-a", "GPU"),
        A2_GPU: EngineConfig(A2_GPU, "engine-a", "model-a2", "GPU"),
    }
    models = {
        **base.models,
        "model-a": ModelSource("model-a", "test/model-a", "1" * 40, None, (), 30),
        "model-a2": ModelSource("model-a2", "test/model-a2", "2" * 40, None, (), 30),
    }
    aliases = {"a": A_GPU, "default": A_GPU}
    return dataclasses.replace(
        base,
        server=ServerConfig(host="127.0.0.1", port=0),
        configurations=configurations,
        models=models,
        aliases=aliases,
    )


def _components(tmp_path: Path, pool: FakeWorkerPool, loads: list[str], fail_vad: bool = False) -> Components:
    def load_vad() -> None:
        loads.append("vad")
        if fail_vad:
            raise RuntimeError("fake VAD failure")

    return Components(FakeDecoder(tmp_path / "audio"), FakeSplitter(vad=FakeVad()), OverlapMerger(2), pool, FakeVad(), load_vad)


def test_serve_opens_after_the_load_and_stops_cleanly(tmp_path: Path) -> None:
    async def main() -> None:
        pool = FakeWorkerPool({A_GPU: CAPABILITIES, A2_GPU: CAPABILITIES})
        loads: list[str] = []
        stop = asyncio.Event()
        addresses: asyncio.Future[Sequence[str]] = asyncio.get_running_loop().create_future()

        def ready(value: Sequence[str]) -> None:
            # The server opens only after the load of the detector and the start of the pool.
            assert loads == ["vad"] and pool.started
            addresses.set_result(value)

        task = asyncio.create_task(serve(_config(), _components(tmp_path, pool, loads), stop, ready))
        base = f"http://{(await addresses)[0]}"
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{base}/v1/models") as response:
                assert response.status == 200
                assert [entry["id"] for entry in (await response.json())["data"]] == [A_GPU, A2_GPU, "a", "default"]
            form = aiohttp.FormData()
            form.add_field("file", upload(1), filename="a.wav")
            form.add_field("model", A_GPU)
            waiting = asyncio.create_task(session.post(f"{base}/v1/audio/transcriptions", data=form))
            while not pool.running():
                await asyncio.sleep(0.001)
            stop.set()
            # The stop cancels the request that waits for its chunk, and its client gets 503.
            response = await waiting
            assert response.status == 503
            assert (await response.json())["error"]["code"] == "service_stopping"
        assert await task == EXIT_OK
        assert pool.stopped

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


def test_serve_does_not_open_when_the_stop_comes_during_the_load(tmp_path: Path) -> None:
    async def main() -> None:
        pool = FakeWorkerPool({A_GPU: CAPABILITIES})
        stop = asyncio.Event()
        loads: list[str] = []
        loop = asyncio.get_running_loop()

        async def set_stop() -> None:
            stop.set()

        def load_vad() -> None:
            # The load runs in a thread, like a signal during the load. The load ends after the stop is set.
            asyncio.run_coroutine_threadsafe(set_stop(), loop).result(TEST_TIMEOUT_S)

        components = dataclasses.replace(_components(tmp_path, pool, loads), load_vad=load_vad)

        def ready(value: Sequence[str]) -> None:
            raise AssertionError("the server must not open")

        assert await serve(_config(), components, stop, ready) == EXIT_OK
        assert pool.started and pool.stopped

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


@pytest.mark.parametrize("failure", ["vad", "pool"])
def test_serve_stops_with_an_error_when_a_model_does_not_load(
    tmp_path: Path, failure: str, capsys: pytest.CaptureFixture[str]
) -> None:
    async def main() -> None:
        pool = FailingPool({A_GPU: CAPABILITIES}) if failure == "pool" else FakeWorkerPool({A_GPU: CAPABILITIES})
        loads: list[str] = []
        components = _components(tmp_path, pool, loads, fail_vad=failure == "vad")

        def ready(value: Sequence[str]) -> None:
            raise AssertionError("the server must not open")

        assert await serve(_config(), components, asyncio.Event(), ready) == EXIT_FAILURE
        # After a failed load of the detector, the pool does not start.
        assert pool.started is False
        assert pool.stopped is (failure == "pool")

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))
    assert "error:" in capsys.readouterr().err
