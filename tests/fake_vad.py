"""A fake voice activity detector for the tests of the splitter.

The fake gives the probability 0 to each frame that starts in a pause, and 1 to each other frame.
It counts its calls.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy

from gustaw_audio_service.main.vad import FRAME_SAMPLES, Probabilities, VoiceActivityDetector, frame_count
from gustaw_audio_service.shared import SAMPLE_RATE, Audio


class FakeVad(VoiceActivityDetector):
    """pauses holds (start, end) in seconds from the start of the audio."""

    def __init__(self, pauses: Sequence[tuple[float, float]] = ()) -> None:
        self.pauses = tuple(pauses)
        self.calls = 0

    def speech_probabilities(self, audio: Audio) -> Probabilities:
        self.calls += 1
        frames = frame_count(audio.size)
        starts = numpy.arange(frames) * FRAME_SAMPLES / SAMPLE_RATE
        probabilities = numpy.ones(frames, dtype=numpy.float32)
        for start, end in self.pauses:
            probabilities[(starts >= start) & (starts < end)] = 0.0
        return probabilities
