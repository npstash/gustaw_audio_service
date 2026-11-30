"""The chunks of a request: the output of the splitter and the input of the merger (DESIGN, section 6.2.5).

A chunk is a part of the decoded audio. The positions are sample indices from the start of the
audio, at SAMPLE_RATE.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

from gustaw_audio_service.shared import SAMPLE_RATE


class CutKind(enum.Enum):
    """The kind of the cut before a chunk."""

    # The first chunk of the audio: no cut before it.
    NONE = "none"
    # A cut at the middle of a silence. The chunk starts at the cut.
    SILENCE = "silence"
    # A cut at the maximum chunk length. The chunk starts OVERLAP before the cut.
    OVERLAP = "overlap"


@dataclass(frozen=True)
class Chunk:
    """One chunk of the audio.

    index is the position of the chunk in the audio, from 0. start and end are sample indices:
    the chunk holds the samples from start to end, without end. overlap is the number of samples
    at the start of the chunk that the chunk before it also holds. It is not zero only after a
    cut of the kind OVERLAP.
    """

    index: int
    start: int
    end: int
    overlap: int
    cut_before: CutKind

    def __post_init__(self) -> None:
        if self.index < 0 or self.start < 0 or self.end <= self.start:
            raise ValueError(f"not a valid chunk: {self}")
        if self.overlap < 0 or self.overlap >= self.end - self.start:
            raise ValueError(f"not a valid overlap: {self}")
        if (self.overlap > 0) != (self.cut_before is CutKind.OVERLAP):
            raise ValueError(f"only a cut of the kind overlap has an overlap: {self}")

    @property
    def samples(self) -> int:
        """Return the number of samples of the chunk, with the overlap."""
        return self.end - self.start

    @property
    def start_s(self) -> float:
        """Return the start of the chunk in seconds from the start of the audio."""
        return self.start / SAMPLE_RATE

    @property
    def end_s(self) -> float:
        """Return the end of the chunk in seconds from the start of the audio."""
        return self.end / SAMPLE_RATE

    @property
    def overlap_s(self) -> float:
        """Return the length of the overlap in seconds."""
        return self.overlap / SAMPLE_RATE

    @property
    def duration_s(self) -> float:
        """Return the length of the chunk in seconds, with the overlap."""
        return self.samples / SAMPLE_RATE
