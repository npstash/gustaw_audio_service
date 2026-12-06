"""The start and the stop of the service (DESIGN, sections 4 and 6.1.6, "serve").

serve loads the voice activity detector and starts the worker pool. Only then does the HTTP
server open. A failed load stops serve with EXIT_FAILURE. When the stop event is set, serve
closes the listening socket, cancels each request, waits for the handlers and stops the pool.
"""
from __future__ import annotations

import asyncio
import logging
import signal
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from aiohttp import web

from gustaw_audio_service.config import Config
from gustaw_audio_service.main.api import Api
from gustaw_audio_service.main.decoder import Decoder, audio_dir
from gustaw_audio_service.main.ffmpeg_decoder import FfmpegDecoder
from gustaw_audio_service.main.jobs import MemoryJobStore
from gustaw_audio_service.main.merger import Merger, OverlapMerger
from gustaw_audio_service.main.openvino_vad import OpenVinoVad, vad_model_path
from gustaw_audio_service.main.process_pool import ProcessWorkerPool, worker_specs
from gustaw_audio_service.main.service import ScheduledTranscriptionService
from gustaw_audio_service.main.splitter import Splitter, VadSplitter
from gustaw_audio_service.main.vad import VoiceActivityDetector
from gustaw_audio_service.main.worker_pool import WorkerPool
from gustaw_audio_service.shared import WorkerLoadError

EXIT_OK: int = 0
EXIT_FAILURE: int = 1
# The time for the handlers to end after the stop, in seconds.
SHUTDOWN_TIMEOUT_S: float = 10.0
LOG_FORMAT: str = "%(asctime)s %(levelname)s %(name)s: %(message)s"

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Components:
    """The parts of the service.

    vad is the voice activity detector of the splitter and of the preprocessing. load_vad loads it; it blocks.
    """

    decoder: Decoder
    splitter: Splitter
    merger: Merger
    pool: WorkerPool
    vad: VoiceActivityDetector
    load_vad: Callable[[], None]


def default_components(config: Config, models_root: Path) -> Components:
    """Return the components of the configuration with the models of models_root.

    Raise UnknownEngineError for a configuration with an engine that has no provider.
    """
    vad = OpenVinoVad(vad_model_path(config, models_root), config.split.vad_device)
    return Components(
        decoder=FfmpegDecoder(audio_dir(), config.decode.concurrency),
        splitter=VadSplitter(vad, config.split.overlap_s, config.split.min_silence_s),
        merger=OverlapMerger(config.merge.min_match_words),
        pool=ProcessWorkerPool(worker_specs(config, models_root), config.workers.chunk_timeout_s),
        vad=vad,
        load_vad=vad.load,
    )


def _address(value: object) -> str:
    """Return host:port for the address of a TCP socket, else the address as text."""
    if isinstance(value, tuple) and len(value) >= 2:
        return f"{value[0]}:{value[1]}"
    return str(value)


def _error(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


async def serve(
    config: Config,
    components: Components,
    stop: asyncio.Event,
    ready: Callable[[Sequence[str]], None] | None = None,
) -> int:
    """Run the service until stop is set. Return the exit code.

    ready gets the addresses of the server (host:port) when it accepts connections.
    """
    try:
        await asyncio.to_thread(components.load_vad)
    except Exception as error:
        _error(f"the voice activity detector did not load: {error}")
        return EXIT_FAILURE
    pool = components.pool
    try:
        await pool.start()
    except WorkerLoadError as error:
        # start stops each worker after a failed load.
        _error(str(error))
        return EXIT_FAILURE
    try:
        if stop.is_set():
            # SIGTERM came during the load: do not open the server.
            _log.info("stopped before the start of the server")
            return EXIT_OK
        service = ScheduledTranscriptionService.from_config(
            config, components.decoder, components.splitter, components.merger, pool, components.vad
        )
        api = Api(config, service, pool, MemoryJobStore(config.jobs.result_ttl_s))
        runner = web.AppRunner(
            api.application(), handler_cancellation=True, access_log=None, shutdown_timeout=SHUTDOWN_TIMEOUT_S
        )
        await runner.setup()
        try:
            site = web.TCPSite(runner, config.server.host, config.server.port)
            try:
                await site.start()
            except OSError as error:
                _error(f"the server cannot listen on {config.server.host}:{config.server.port}: {error}")
                return EXIT_FAILURE
            addresses = [_address(item) for item in runner.addresses]
            _log.info("listening on %s", ", ".join(addresses))
            if ready is not None:
                ready(addresses)
            await stop.wait()
            _log.info("stopping")
            # No new connection; then each request ends.
            await site.stop()
            api.close()
        finally:
            await runner.cleanup()
    finally:
        await pool.stop()
    _log.info("stopped")
    return EXIT_OK


async def _serve_until_signal(config: Config, components: Components) -> int:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for number in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(number, stop.set)
    return await serve(config, components, stop)


def run(config: Config, components: Components) -> int:
    """Run the service until SIGTERM or SIGINT. Log one line for each request to the standard output."""
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=LOG_FORMAT)
    return asyncio.run(_serve_until_signal(config, components))
