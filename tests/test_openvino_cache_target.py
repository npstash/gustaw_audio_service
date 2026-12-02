"""Test of the OpenVINO model cache (CACHE_DIR) with the real models on the target host.

For each worker configuration of the default configuration file with the cache on, a new process
compiles the model and writes the blob. A second new process imports the blob. Both must give the
same text. The mark target deselects the test by default (pytest.ini). Run it on the target host
with the models in the models folder: ./run.sh test -m target_nuc15
"""

import multiprocessing
import shutil
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy
import pytest

from gustaw_audio_service.config import Config, load_config
from gustaw_audio_service.download import is_present, model_dir, models_dir
from gustaw_audio_service.shared import SAMPLE_RATE, Audio
from gustaw_audio_service.worker.process import prepare_caches
from gustaw_audio_service.worker.registry import engine_factory

# A Polish sample of FLEURS (tests/data/README.md).
POLISH_SAMPLE: Path = Path(__file__).parent / "data" / "fleurs_pl_1.wav"
# The worker configurations of the default configuration file with the OpenVINO model cache on.
_CONFIG: Config = load_config()
CACHED_WORKERS: list[str] = [
    item.id for item in _CONFIG.configurations.values() if item.is_worker and _CONFIG.workers.caching(item)
]


def _read_wav(path: Path) -> Audio:
    """Read a 16 kHz mono 16-bit WAV as float32 samples."""
    with wave.open(str(path)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (SAMPLE_RATE, 1, 2)
        data = wav.readframes(wav.getnframes())
    return (numpy.frombuffer(data, dtype=numpy.int16).astype(numpy.float32) / 32768.0).astype(numpy.float32)


def _transcribe(engine: str, model_folder: Path, backend: str, service_cache: Path, openvino_cache: Path) -> str:
    """Run in a new process: load the model with openvino_cache as CACHE_DIR and transcribe the sample.

    NEO_CACHE_DIR is set as the worker sets it: the GPU compiler cache of service_cache stays warm.
    """
    prepare_caches(service_cache, runtime_layer_caching=False)
    provider = engine_factory(engine)()
    provider.load(model_folder, backend, openvino_cache)
    return provider.transcribe(_read_wav(POLISH_SAMPLE), None, None).text


def _in_new_process(engine: str, model_folder: Path, backend: str, service_cache: Path, openvino_cache: Path) -> str:
    """Run _transcribe in a new process of the spawn start method and return the text."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
        return executor.submit(_transcribe, engine, model_folder, backend, service_cache, openvino_cache).result()


@pytest.mark.target
@pytest.mark.target_nuc15
@pytest.mark.parametrize("configuration_id", CACHED_WORKERS)
def test_a_new_process_gives_the_same_text_from_the_openvino_model_cache(configuration_id: str, tmp_path: Path) -> None:
    configuration = _CONFIG.configurations[configuration_id]
    assert configuration.engine is not None and configuration.model is not None and configuration.backend is not None
    root = models_dir()
    model = _CONFIG.models[configuration.model]
    assert is_present(root, model), f"{model.name} is not in {root}: run ./run.sh download"
    folder = model_dir(root, model)
    # A fresh OpenVINO model cache below .local_assets/ (the basetemp of pytest).
    openvino_cache = tmp_path / "openvino_cache"
    openvino_cache.mkdir()
    try:
        first = _in_new_process(configuration.engine, folder, configuration.backend, root.parent, openvino_cache)
        assert any(openvino_cache.iterdir()), "the first process wrote no blob into the OpenVINO model cache"
        second = _in_new_process(configuration.engine, folder, configuration.backend, root.parent, openvino_cache)
    finally:
        # The blobs are up to about 3 GB.
        shutil.rmtree(openvino_cache, ignore_errors=True)
    assert first.strip(), "the process that compiled the model gave no text"
    assert second == first
