"""Test of the engine provider whisper with a real model on the GPU of the target host.

The mark target deselects it by default (pytest.ini). Run it on the target host with the models
in the models folder: ./run.sh test -m target_nuc15
"""

import os

import numpy
import pytest

from gustaw_audio_service.config import load_config
from gustaw_audio_service.download import is_present, model_dir, models_dir
from gustaw_audio_service.shared import SAMPLE_RATE
from gustaw_audio_service.worker.process import NEO_CACHE_ENV, prepare_caches
from gustaw_audio_service.worker.whisper import WhisperProvider

CONFIGURATION_ID: str = "whisper-turbo-gpu"


@pytest.mark.target
@pytest.mark.target_nuc15
def test_whisper_loads_on_the_gpu_and_transcribes(monkeypatch: pytest.MonkeyPatch) -> None:
    # prepare_caches sets NEO_CACHE_DIR if it is empty. monkeypatch removes the value after the test.
    monkeypatch.setenv(NEO_CACHE_ENV, os.environ.get(NEO_CACHE_ENV, ""))
    config = load_config()
    configuration = config.configurations[CONFIGURATION_ID]
    assert configuration.model is not None
    root = models_dir()
    model = config.models[configuration.model]
    assert is_present(root, model), f"{model.name} is not in {root}: run ./run.sh download"
    provider = WhisperProvider()
    provider.load(model_dir(root, model), "GPU", prepare_caches(root.parent, config.workers.caching(configuration)))
    # Two seconds of a quiet tone: the test checks the form of the result, not the text.
    time = numpy.arange(2 * SAMPLE_RATE, dtype=numpy.float32) / SAMPLE_RATE
    audio = (0.01 * numpy.sin(2 * numpy.pi * 440 * time)).astype(numpy.float32)
    result = provider.transcribe(audio, "en", None)
    assert result.language == "en"
    assert result.words is not None
    for segment in result.segments:
        assert 0.0 <= segment.start <= segment.end <= 2.0
    for word in result.words:
        assert 0.0 <= word.start <= word.end <= 2.0
