"""Tests of the engine provider parakeet with the real model on the GPU and the NPU of the target host.

The mark target deselects them by default (pytest.ini). Run them on the target host with the models
in the models folder: ./run.sh test -m target_nuc15
"""

import os
import re
import wave
from pathlib import Path

import numpy
import pytest

from gustaw_audio_service.config import load_config
from gustaw_audio_service.download import is_present, model_dir, models_dir
from gustaw_audio_service.shared import SAMPLE_RATE
from gustaw_audio_service.worker.parakeet import ParakeetProvider
from gustaw_audio_service.worker.process import NEO_CACHE_ENV, prepare_caches

# A Polish sample of FLEURS (tests/data/README.md) and its transcript.
POLISH_SAMPLE = Path(__file__).parent / "data" / "fleurs_pl_1.wav"
POLISH_TEXT = "Według doniesień łupieżcze napady przeciągnęły się na całą noc przy nieobecności policji na ulicach Biszkeku."
# The maximum word error rate against the transcript.
MAX_WORD_ERROR_RATE = 0.2


def _normalized_words(text: str) -> list[str]:
    """Return the words in lowercase with no punctuation."""
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def _word_error_rate(reference: str, hypothesis: str) -> float:
    """Return the edit distance of the normalized words, divided by the number of reference words."""
    ref, hyp = _normalized_words(reference), _normalized_words(hypothesis)
    row = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        diagonal, row[0] = row[0], i
        for j, hyp_word in enumerate(hyp, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (ref_word != hyp_word))
    return row[len(hyp)] / len(ref)


def _read_wav(path: Path) -> numpy.ndarray[tuple[int], numpy.dtype[numpy.float32]]:
    """Read a 16 kHz mono 16-bit WAV as float32 samples."""
    with wave.open(str(path)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (SAMPLE_RATE, 1, 2)
        data = wav.readframes(wav.getnframes())
    return (numpy.frombuffer(data, dtype=numpy.int16).astype(numpy.float32) / 32768.0).astype(numpy.float32)


@pytest.mark.target
@pytest.mark.target_nuc15
@pytest.mark.parametrize("configuration_id", ["parakeet-gpu", "parakeet-npu"])
def test_parakeet_loads_and_transcribes(configuration_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # prepare_caches sets NEO_CACHE_DIR if it is empty. monkeypatch removes the value after the test.
    monkeypatch.setenv(NEO_CACHE_ENV, os.environ.get(NEO_CACHE_ENV, ""))
    config = load_config()
    configuration = config.configurations[configuration_id]
    assert configuration.backend is not None and configuration.model is not None
    root = models_dir()
    model = config.models[configuration.model]
    assert is_present(root, model), f"{model.name} is not in {root}: run ./run.sh download"
    provider = ParakeetProvider()
    caches = prepare_caches(root.parent, config.workers.caching(configuration))
    provider.load(model_dir(root, model), configuration.backend, caches)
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
    # Polish speech: the text is near the transcript, and the word times are in order and in the chunk.
    speech = _read_wav(POLISH_SAMPLE)
    duration = speech.size / SAMPLE_RATE
    result = provider.transcribe(speech, None, None)
    assert result.language is None
    assert _word_error_rate(POLISH_TEXT, result.text) <= MAX_WORD_ERROR_RATE, result.text
    assert result.words is not None and len(result.words) > 0
    starts = [word.start for word in result.words]
    assert starts == sorted(starts)
    for word in result.words:
        assert 0.0 <= word.start <= word.end <= duration
