"""Tests of the silences of the voice activity detector, and of the imports of the main process."""

import subprocess
import sys

import numpy
import numpy.typing
import pytest

from gustaw_audio_service.main.vad import (
    FRAME_SAMPLES,
    SILENCE_THRESHOLD,
    SPEECH_THRESHOLD,
    Silence,
    Speech,
    find_silences,
    find_speech,
    frame_count,
)


def _probabilities(*values: float) -> numpy.typing.NDArray[numpy.float32]:
    return numpy.array(values, dtype=numpy.float32)


def test_thresholds_are_the_silero_defaults() -> None:
    assert SPEECH_THRESHOLD == 0.5
    assert SILENCE_THRESHOLD == pytest.approx(0.35)
    assert frame_count(1) == 1
    assert frame_count(FRAME_SAMPLES) == 1
    assert frame_count(FRAME_SAMPLES + 1) == 2


def test_hysteresis_keeps_speech_between_the_thresholds() -> None:
    frames = 8
    samples = frames * FRAME_SAMPLES
    # Speech from frame 1. 0.4 is between the thresholds: speech goes on. 0.2 ends it at frame 3.
    # 0.4 does not start speech again: the pause goes on to frame 6.
    probabilities = _probabilities(0.1, 0.9, 0.4, 0.2, 0.4, 0.4, 0.6, 0.9)
    assert find_silences(probabilities, samples, FRAME_SAMPLES) == (
        Silence(0, FRAME_SAMPLES),
        Silence(3 * FRAME_SAMPLES, 6 * FRAME_SAMPLES),
    )


def test_find_speech_gives_the_speech_parts_with_the_same_hysteresis() -> None:
    frames = 8
    samples = frames * FRAME_SAMPLES - 100
    probabilities = _probabilities(0.1, 0.9, 0.4, 0.2, 0.4, 0.4, 0.6, 0.9)
    # Speech from frame 1 to frame 3, and from frame 6 to the last sample, not to the padded frame.
    assert find_speech(probabilities, samples) == (
        Speech(FRAME_SAMPLES, 3 * FRAME_SAMPLES),
        Speech(6 * FRAME_SAMPLES, samples),
    )
    assert find_speech(_probabilities(0.0, 0.4), 2 * FRAME_SAMPLES) == ()
    assert find_speech(_probabilities(0.5, 0.36), 2 * FRAME_SAMPLES) == (Speech(0, 2 * FRAME_SAMPLES),)
    with pytest.raises(ValueError):
        find_speech(_probabilities(0.9, 0.9), FRAME_SAMPLES)


def test_short_pauses_are_not_silences_and_the_last_pause_ends_at_the_audio() -> None:
    samples = 6 * FRAME_SAMPLES - 100
    probabilities = _probabilities(0.9, 0.0, 0.9, 0.9, 0.0, 0.0)
    # The pause of one frame is too short. The last pause ends at the last sample, not at the padded frame.
    assert find_silences(probabilities, samples, 2 * FRAME_SAMPLES - 100) == (Silence(4 * FRAME_SAMPLES, samples),)
    assert find_silences(probabilities, samples, 2 * FRAME_SAMPLES) == ()
    assert find_silences(_probabilities(0.0, 0.0), 2 * FRAME_SAMPLES, 1) == (Silence(0, 2 * FRAME_SAMPLES),)


def test_wrong_number_of_probabilities_raises() -> None:
    with pytest.raises(ValueError):
        find_silences(_probabilities(0.0, 0.0), FRAME_SAMPLES, 1)


def test_main_process_modules_of_the_split_do_not_import_openvino() -> None:
    code = (
        "import sys, gustaw_audio_service.main.decoder, gustaw_audio_service.main.ffmpeg_decoder, "
        "gustaw_audio_service.main.splitter, gustaw_audio_service.main.merger, "
        "gustaw_audio_service.main.openvino_vad; "
        "print(sorted(name for name in sys.modules if name.startswith('openvino')))"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"


def test_the_telemetry_block_stops_the_import_of_the_conversion_tool() -> None:
    code = (
        "import sys; from gustaw_audio_service.shared import block_openvino_telemetry; "
        "block_openvino_telemetry(); block_openvino_telemetry(); import openvino, openvino_genai; "
        "openvino.Core(); "
        "print(sorted(name for name in sys.modules if name.startswith(('openvino.tools.ovc', 'openvino_telemetry'))))"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"
