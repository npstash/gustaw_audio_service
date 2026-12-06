"""Tests of the voice activity detector with the real model VAD_MODEL of the configuration on VAD_DEVICE.

The mark target deselects them by default (pytest.ini). Run them with the model in the models
folder (./run.sh download): ./run.sh test -m target_vad_model
"""

import asyncio
from pathlib import Path

import numpy
import pytest

from gustaw_audio_service.config import load_config
from gustaw_audio_service.download import is_present, models_dir
from gustaw_audio_service.main.chunks import CutKind
from gustaw_audio_service.main.decoder import DecodedAudio
from gustaw_audio_service.main.openvino_vad import OpenVinoVad, vad_model_path
from gustaw_audio_service.main.splitter import VadSplitter, seconds_to_samples
from gustaw_audio_service.main.vad import SPEECH_THRESHOLD, frame_count
from gustaw_audio_service.shared import SAMPLE_RATE

pytestmark = [pytest.mark.target, pytest.mark.target_vad_model]


def _vad() -> OpenVinoVad:
    config = load_config()
    root = models_dir()
    name = config.split.vad_model
    assert is_present(root, config.models[name]), f"{name} is not in {root}: run ./run.sh download"
    vad = OpenVinoVad(vad_model_path(config, root), config.split.vad_device)
    vad.load()
    return vad


def test_the_model_gives_one_low_probability_for_each_frame_of_quiet_audio() -> None:
    vad = _vad()
    # 1.1 s: the last frame is a partial frame.
    generator = numpy.random.default_rng(1)
    audio = (0.001 * generator.standard_normal(int(1.1 * SAMPLE_RATE))).astype(numpy.float32)
    first = vad.speech_probabilities(audio)
    assert first.shape == (frame_count(audio.size),)
    assert first.dtype == numpy.float32
    assert numpy.all((first >= 0.0) & (first < SPEECH_THRESHOLD))
    # Each call starts with a new state: the same audio gives the same probabilities.
    assert numpy.allclose(vad.speech_probabilities(audio), first)


def test_the_splitter_cuts_quiet_audio_at_the_middle_of_the_window(tmp_path: Path) -> None:
    samples = seconds_to_samples(40.0)
    path = tmp_path / "audio.f32"
    numpy.zeros(samples, dtype="<f4").tofile(path)
    with DecodedAudio(path, samples) as audio:

        async def main() -> tuple[CutKind, ...]:
            chunks = (await VadSplitter(_vad(), 4.0, 0.3).split(audio, 30.0)).chunks
            assert chunks[0].end == seconds_to_samples(22.5)
            return tuple(chunk.cut_before for chunk in chunks)

        assert asyncio.run(main()) == (CutKind.NONE, CutKind.SILENCE)
