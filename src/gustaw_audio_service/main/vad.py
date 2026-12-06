"""The interface of the voice activity detector, and the silences and the speech parts of its output (DESIGN, section 6.2.5).

The splitter and the preprocessing use only this interface. OpenVinoVad of openvino_vad.py implements it with Silero
VAD. The tests use a fake. The constants follow get_speech_timestamps and OnnxWrapper of
snakers4/silero-vad v6.2.3 (src/silero_vad/utils_vad.py).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy
import numpy.typing

from gustaw_audio_service.shared import Audio

# VAD_FRAME (DESIGN, section 12): the number of new samples in each frame of the detector at SAMPLE_RATE.
FRAME_SAMPLES: int = 512
# VAD_CONTEXT: the number of samples of the frame before that go in front of each frame at SAMPLE_RATE.
CONTEXT_SAMPLES: int = 64
# VAD_SPEECH_THRESHOLD: a frame with this speech probability or more starts speech; threshold of
# get_speech_timestamps.
SPEECH_THRESHOLD: float = 0.5
# VAD_SILENCE_THRESHOLD: a frame with a speech probability below this value ends speech; the default
# neg_threshold of get_speech_timestamps, max(threshold - 0.15, 0.01).
SILENCE_THRESHOLD: float = max(SPEECH_THRESHOLD - 0.15, 0.01)

# One speech probability for each frame.
type Probabilities = numpy.typing.NDArray[numpy.float32]


@dataclass(frozen=True)
class Silence:
    """A pause. start and end are sample indices from the start of the audio, end not included."""

    start: int
    end: int


class VoiceActivityDetector(ABC):
    """Give the speech probability of each frame of an audio."""

    @abstractmethod
    def speech_probabilities(self, audio: Audio) -> Probabilities:
        """Return one probability from 0 to 1 for each frame of FRAME_SAMPLES samples.

        The number of frames is the number of samples divided by FRAME_SAMPLES, rounded up. The
        call blocks: run it in a thread. Two calls can run at the same time.
        """


@dataclass(frozen=True)
class Speech:
    """A speech part. start and end are sample indices from the start of the audio, end not included."""

    start: int
    end: int


def frame_count(samples: int) -> int:
    """Return the number of frames of the detector for this number of samples."""
    return -(-samples // FRAME_SAMPLES)


def _speech_frames(probabilities: Probabilities, samples: int) -> list[bool]:
    """Return True for each frame of speech: from a frame with SPEECH_THRESHOLD or more to a frame below SILENCE_THRESHOLD.

    Raise ValueError if the number of probabilities is not frame_count(samples).
    """
    if probabilities.ndim != 1 or probabilities.size != frame_count(samples):
        raise ValueError(f"expected {frame_count(samples)} probabilities, not {probabilities.shape}")
    frames: list[bool] = []
    speech = False
    for probability in probabilities.tolist():
        if speech and probability < SILENCE_THRESHOLD:
            speech = False
        elif not speech and probability >= SPEECH_THRESHOLD:
            speech = True
        frames.append(speech)
    return frames


def find_speech(probabilities: Probabilities, samples: int) -> tuple[Speech, ...]:
    """Return the speech parts, in the order of the audio, with the hysteresis of find_silences.

    A part is a run of speech frames. The end of the last part is not after the last sample. Raise
    ValueError if the number of probabilities is not frame_count(samples).
    """
    parts: list[Speech] = []
    start: int | None = None
    for frame, speech in enumerate(_speech_frames(probabilities, samples)):
        position = frame * FRAME_SAMPLES
        if speech and start is None:
            start = position
        elif not speech and start is not None:
            parts.append(Speech(start, position))
            start = None
    if start is not None:
        parts.append(Speech(start, samples))
    return tuple(parts)


def find_silences(probabilities: Probabilities, samples: int, min_silence_samples: int) -> tuple[Silence, ...]:
    """Return the pauses of min_silence_samples or longer, in the order of the audio.

    A frame is speech from the first frame with SPEECH_THRESHOLD or more until the next frame
    below SILENCE_THRESHOLD. Each other frame is a pause, also the frames before the first
    speech. The end of the last pause is not after the last sample. Raise ValueError if the
    number of probabilities is not frame_count(samples).
    """
    silences: list[Silence] = []
    pause_start: int | None = 0
    for frame, speech in enumerate(_speech_frames(probabilities, samples)):
        position = frame * FRAME_SAMPLES
        if speech and pause_start is not None:
            if position - pause_start >= min_silence_samples:
                silences.append(Silence(pause_start, position))
            pause_start = None
        elif not speech and pause_start is None:
            pause_start = position
    if pause_start is not None and samples - pause_start >= min_silence_samples:
        silences.append(Silence(pause_start, samples))
    return tuple(silences)
