"""Tests of the engine provider parakeet with the real model on the GPU and the NPU of the target host.

The mark target deselects them by default (pytest.ini). Run them on the target host with the models
in the models folder: ./run.sh test -m target_nuc15
"""

import os

import numpy
import pytest

from gustaw_audio_service.config import load_config
from gustaw_audio_service.download import is_present, model_dir, models_dir
from gustaw_audio_service.shared import SAMPLE_RATE
from gustaw_audio_service.worker.parakeet import ParakeetProvider
from gustaw_audio_service.worker.process import NEO_CACHE_ENV, prepare_caches


@pytest.mark.target
@pytest.mark.target_nuc15
@pytest.mark.parametrize("configuration_id", ["parakeet-gpu", "parakeet-npu"])
def test_parakeet_loads_and_transcribes(configuration_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # prepare_caches sets NEO_CACHE_DIR if it is empty. monkeypatch removes the value after the test.
    monkeypatch.setenv(NEO_CACHE_ENV, os.environ.get(NEO_CACHE_ENV, ""))
    config = load_config()
    configuration = config.configurations[configuration_id]
    assert configuration.backend is not None
    root = models_dir()
    model = config.models[configuration.model]
    assert is_present(root, model), f"{model.name} is not in {root}: run ./run.sh download"
    provider = ParakeetProvider()
    provider.load(model_dir(root, model), configuration.backend, prepare_caches(root.parent))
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
