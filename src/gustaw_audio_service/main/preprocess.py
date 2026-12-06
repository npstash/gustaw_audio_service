"""The preprocessing of a chunk: only its speech parts go to the worker (DESIGN, section 6.1.4, "Preprocessing").

chunk_speech gives the speech parts of a chunk with the margin. join puts them one after the
other with no gap, and gives the time map. The time map changes the times of the chunk result of
the joined audio back to times of the chunk.
"""
from __future__ import annotations

import bisect
import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from gustaw_audio_service.main.chunks import Chunk
from gustaw_audio_service.main.vad import Speech
from gustaw_audio_service.shared import SAMPLE_RATE, Audio, ChunkResult, Segment, Word

# The chunk result of a chunk with no speech part.
EMPTY_RESULT: ChunkResult = ChunkResult(text="", language=None, segments=(), words=())


def chunk_speech(speech: Sequence[Speech], chunk: Chunk, margin: int) -> tuple[Speech, ...]:
    """Return the speech parts of the chunk, in samples from the start of the chunk.

    speech holds the parts of the full audio, in samples from its start, in the order of the
    audio. Each part in the chunk gets margin samples before and after it, inside the chunk.
    Parts that touch or overlap become one part.
    """
    parts: list[Speech] = []
    for item in speech:
        start = max(item.start, chunk.start)
        end = min(item.end, chunk.end)
        if end <= start:
            continue
        start = max(start - margin, chunk.start) - chunk.start
        end = min(end + margin, chunk.end) - chunk.start
        if parts and start <= parts[-1].end:
            parts[-1] = Speech(parts[-1].start, max(parts[-1].end, end))
        else:
            parts.append(Speech(start, end))
    return tuple(parts)


def shift(speech: Sequence[Speech], offset: int) -> tuple[Speech, ...]:
    """Return the parts with offset samples added to each position."""
    return tuple(Speech(item.start + offset, item.end + offset) for item in speech)


@dataclass(frozen=True)
class TimeMap:
    """The positions of the parts in the joined audio and in the chunk, in samples.

    starts holds the start of each part in the joined audio, sources its start in the chunk, and
    lengths its number of samples.
    """

    starts: tuple[int, ...]
    sources: tuple[int, ...]
    lengths: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.starts or not len(self.starts) == len(self.sources) == len(self.lengths):
            raise ValueError("a time map needs at least one part, with a start, a source and a length for each")

    def start_s(self, seconds: float) -> float:
        """Return the chunk time of a start time of the joined audio: a start at a join goes to the part after it."""
        position = seconds * SAMPLE_RATE
        index = max(0, bisect.bisect_right(self.starts, position) - 1)
        offset = min(max(position - self.starts[index], 0.0), self.lengths[index])
        return (self.sources[index] + offset) / SAMPLE_RATE

    def end_s(self, seconds: float) -> float:
        """Return the chunk time of an end time of the joined audio: an end at a join goes to the part before it."""
        position = seconds * SAMPLE_RATE
        ends = [start + length for start, length in zip(self.starts, self.lengths)]
        index = min(bisect.bisect_left(ends, position), len(ends) - 1)
        offset = min(max(position - self.starts[index], 0.0), self.lengths[index])
        return (self.sources[index] + offset) / SAMPLE_RATE

    def apply(self, result: ChunkResult) -> ChunkResult:
        """Return the result with each word time and each segment time in times of the chunk."""

        segments = tuple(self._segment(segment) for segment in result.segments)
        words = None if result.words is None else tuple(self._word(word) for word in result.words)
        return dataclasses.replace(result, segments=segments, words=words)

    def _span(self, start: float, end: float) -> tuple[float, float]:
        mapped = self.start_s(start)
        return mapped, max(mapped, self.end_s(end))

    def _segment(self, segment: Segment) -> Segment:
        start, end = self._span(segment.start, segment.end)
        return dataclasses.replace(segment, start=start, end=end)

    def _word(self, word: Word) -> Word:
        start, end = self._span(word.start, word.end)
        return dataclasses.replace(word, start=start, end=end)


def join(audio: Audio, parts: Sequence[Speech]) -> tuple[Audio, TimeMap]:
    """Return the samples of the parts one after the other, and the time map. parts must not be empty."""
    if not parts:
        raise ValueError("no speech part to join")
    starts: list[int] = []
    position = 0
    for part in parts:
        starts.append(position)
        position += part.end - part.start
    joined = numpy.concatenate([audio[part.start : part.end] for part in parts])
    time_map = TimeMap(tuple(starts), tuple(part.start for part in parts), tuple(part.end - part.start for part in parts))
    return joined, time_map

