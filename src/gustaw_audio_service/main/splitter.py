"""The splitter: decoded audio in, chunks out (DESIGN, sections 6.1.4 and 6.2.5).

Audio that is not longer than the maximum chunk length is one chunk, with no voice activity
detector. Longer audio goes through the detector one time, in a thread. Then plan_chunks cuts at
the last silence of each window, else at the maximum length with an overlap. The split gives the
speech probabilities of the detector to the preprocessing.
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from gustaw_audio_service.main.chunks import Chunk, CutKind
from gustaw_audio_service.main.decoder import DecodedAudio
from gustaw_audio_service.main.vad import Probabilities, Silence, VoiceActivityDetector, find_silences
from gustaw_audio_service.shared import SAMPLE_RATE


def seconds_to_samples(seconds: float) -> int:
    """Return the number of samples of a time at SAMPLE_RATE, rounded to the nearest integer."""
    return round(seconds * SAMPLE_RATE)


def _cut_in_window(silences: Sequence[Silence], low: int, high: int) -> int | None:
    """Return the middle of the part in the window of the last silence that has a part in it."""
    for silence in reversed(silences):
        start = max(silence.start, low)
        end = min(silence.end, high)
        if end > start:
            return (start + end) // 2
    return None


def _check_lengths(max_samples: int, overlap_samples: int) -> None:
    """Raise ValueError if the overlap is not more than zero and less than half of the maximum."""
    if max_samples < 2:
        raise ValueError("the maximum chunk length is too short")
    if not 0 < overlap_samples < max_samples // 2:
        raise ValueError("the overlap must be more than zero and less than half of the maximum chunk length")


def plan_chunks(samples: int, max_samples: int, silences: Sequence[Silence], overlap_samples: int) -> tuple[Chunk, ...]:
    """Return the chunks of audio with this number of samples.

    No chunk is longer than max_samples, with its overlap. The window of a cut starts at half of
    max_samples after the start of the chunk and ends at max_samples. The splitter cuts at the
    middle of the part in the window of the last silence that has a part in the window. With no
    silence in the window, it cuts at max_samples, and the next chunk starts overlap_samples
    before the cut. silences must be in the order of the audio.
    """
    if samples <= 0:
        raise ValueError("the audio has no samples")
    _check_lengths(max_samples, overlap_samples)
    chunks: list[Chunk] = []
    start = 0
    overlap = 0
    cut_before = CutKind.NONE
    while samples - start > max_samples:
        high = start + max_samples
        cut = _cut_in_window(silences, start + max_samples // 2, high)
        if cut is not None:
            chunks.append(Chunk(len(chunks), start, cut, overlap, cut_before))
            start, overlap, cut_before = cut, 0, CutKind.SILENCE
        else:
            chunks.append(Chunk(len(chunks), start, high, overlap, cut_before))
            start, overlap, cut_before = high - overlap_samples, overlap_samples, CutKind.OVERLAP
    chunks.append(Chunk(len(chunks), start, samples, overlap, cut_before))
    return tuple(chunks)


@dataclass(frozen=True)
class Split:
    """The output of a split: the chunks in the order of the audio, and the speech probabilities of the full audio.

    probabilities is None if the splitter did not run the voice activity detector.
    """

    chunks: tuple[Chunk, ...]
    probabilities: Probabilities | None = None


class Splitter(ABC):
    """Cut the decoded audio of a request into chunks. Use it in the event loop of the main process."""

    @abstractmethod
    async def split(self, audio: DecodedAudio, max_chunk_s: float) -> Split:
        """Return the chunks of the audio, in the order of the audio, for the maximum chunk length in seconds.

        The result also has the speech probabilities of the full audio if the split ran the detector.

        max_chunk_s is max_chunk_s of the model of the worker of the request. The caller must not close
        the audio before the call returns. Raise ValueError for a maximum that is not valid, also
        for audio that is not longer than the maximum.
        """


class VadSplitter(Splitter):
    """The splitter with a voice activity detector.

    overlap_s is OVERLAP and min_silence_s is MIN_SILENCE. The detector runs in a thread: the
    event loop does not wait for it.
    """

    def __init__(self, vad: VoiceActivityDetector, overlap_s: float, min_silence_s: float) -> None:
        self._vad = vad
        self._overlap = seconds_to_samples(overlap_s)
        self._min_silence = seconds_to_samples(min_silence_s)
        if self._min_silence < 1:
            raise ValueError("the minimum silence must be at least one sample")

    async def split(self, audio: DecodedAudio, max_chunk_s: float) -> Split:
        samples = audio.sample_count
        max_samples = seconds_to_samples(max_chunk_s)
        # Check the lengths also for short audio: a configuration that is not valid fails at once.
        _check_lengths(max_samples, self._overlap)
        if samples <= max_samples:
            return Split((Chunk(0, 0, samples, 0, CutKind.NONE),))
        probabilities = await asyncio.to_thread(self._vad.speech_probabilities, audio.samples())
        silences = find_silences(probabilities, samples, self._min_silence)
        return Split(plan_chunks(samples, max_samples, silences, self._overlap), probabilities)
