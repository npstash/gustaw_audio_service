"""The merger: chunk results in, the transcript of the request out (DESIGN, sections 6.1.4 and 6.2.5).

All times of the transcript are in seconds from the start of the audio. After a cut at a silence,
the merger joins the chunks. After a cut with an overlap, it finds the join point in the words of
the overlap. It then removes the text of the overlap from one of the two chunks.
"""
from __future__ import annotations

import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from gustaw_audio_service.main.chunks import Chunk, CutKind
from gustaw_audio_service.shared import ChunkResult

# The code of the warning for an overlap whose text can be in the transcript two times.
OVERLAP_KEPT: str = "overlap_text_kept"


@dataclass(frozen=True)
class TranscriptSegment:
    """A segment of the transcript, with the language of its chunk."""

    start: float
    end: float
    text: str
    language: str | None


@dataclass(frozen=True)
class TranscriptWord:
    """A word of the transcript. The transcript has words only inside the service."""

    start: float
    end: float
    word: str


@dataclass(frozen=True)
class MergeWarning:
    """A warning of the merge. code is a fixed name, e.g. OVERLAP_KEPT."""

    code: str
    message: str


@dataclass(frozen=True)
class Transcript:
    """The merged result of a request.

    text is the texts of the segments, separated by one space. language is the language with the
    most audio, or None. words is None if a chunk has no word times.
    """

    text: str
    language: str | None
    duration_s: float
    segments: tuple[TranscriptSegment, ...]
    words: tuple[TranscriptWord, ...] | None
    warnings: tuple[MergeWarning, ...]


def normalize_word(word: str) -> str:
    """Return the word in lowercase with no punctuation and no white space at the ends."""
    return "".join(char for char in word.lower() if not unicodedata.category(char).startswith("P")).strip()


class Merger(ABC):
    """Join the chunk results of a request."""

    @abstractmethod
    def merge(self, results: Sequence[tuple[Chunk, ChunkResult]]) -> Transcript:
        """Return the transcript of the chunk results.

        results holds each chunk of the request with its result, in the order of the chunks. The
        times of each result are from the start of its chunk. Raise ValueError if results is
        empty, or if the indices of the chunks are not 0 to the number of chunks minus 1 in this order.
        """


def _chunk_segments(chunk: Chunk, result: ChunkResult) -> list[TranscriptSegment]:
    """Return the segments of the chunk with times from the start of the audio, without empty texts."""
    offset = chunk.start_s
    segments = [
        TranscriptSegment(offset + segment.start, offset + segment.end, segment.text.strip(), result.language)
        for segment in result.segments
        if segment.text.strip()
    ]
    if not segments and result.text.strip():
        segments.append(TranscriptSegment(chunk.start_s, chunk.end_s, result.text.strip(), result.language))
    return segments


def _chunk_words(chunk: Chunk, result: ChunkResult) -> list[TranscriptWord] | None:
    if result.words is None:
        return None
    offset = chunk.start_s
    return [TranscriptWord(offset + word.start, offset + word.end, word.word.strip()) for word in result.words]


def _words_text(words: Sequence[TranscriptWord]) -> str:
    return " ".join(word.word for word in words if word.word)


def _trim_end(
    segments: Sequence[TranscriptSegment], words: Sequence[TranscriptWord], join: float
) -> list[TranscriptSegment]:
    """Remove the segments after the join and shorten a segment across it to the words before the join."""
    kept: list[TranscriptSegment] = []
    for segment in segments:
        if segment.end <= join:
            kept.append(segment)
        elif segment.start < join:
            text = _words_text([word for word in words if segment.start <= word.start < join])
            if text:
                kept.append(TranscriptSegment(segment.start, join, text, segment.language))
    return kept


def _trim_start(
    segments: Sequence[TranscriptSegment], words: Sequence[TranscriptWord], join: float
) -> list[TranscriptSegment]:
    """Remove the segments before the join and shorten a segment across it to the words from the join."""
    kept: list[TranscriptSegment] = []
    for segment in segments:
        if segment.start >= join:
            kept.append(segment)
        elif segment.end > join:
            text = _words_text([word for word in words if join <= word.start < segment.end])
            if text:
                kept.append(TranscriptSegment(join, segment.end, text, segment.language))
    return kept


def _language(results: Sequence[tuple[Chunk, ChunkResult]]) -> str | None:
    """Return the language with the most audio, counted without the overlaps. The first one wins a tie."""
    # Count in samples: a sum of integers has no rounding error, so a tie is exact.
    totals: dict[str, int] = {}
    for chunk, result in results:
        if result.language is not None:
            totals[result.language] = totals.get(result.language, 0) + chunk.samples - chunk.overlap
    if not totals:
        return None
    return max(totals, key=lambda language: totals[language])


class OverlapMerger(Merger):
    """The merger of DESIGN, section 6.1.4. min_match_words is MERGE_MIN_MATCH_WORDS."""

    def __init__(self, min_match_words: int) -> None:
        if min_match_words < 1:
            raise ValueError("min_match_words must be at least 1")
        self._min_match = min_match_words

    def _join_times(
        self,
        before: Sequence[TranscriptWord],
        after: Sequence[TranscriptWord] | None,
        overlap_start: float,
        overlap_end: float,
    ) -> tuple[float, float]:
        """Return the end of the chunk before and the start of the chunk after.

        The words of the chunk before that end after the start of the overlap are the words of
        the overlap. A match is the first run of min_match_words normalized words of the overlap
        that is also in the chunk after, at a word that starts before the end of the overlap.
        Without a match, both times are the start of the overlap.
        """
        if after is None:
            return overlap_start, overlap_start
        first = [(word, normalize_word(word.word)) for word in before if word.end > overlap_start]
        first = [(word, key) for word, key in first if key]
        second = [(word, normalize_word(word.word)) for word in after]
        second = [(word, key) for word, key in second if key]
        size = self._min_match
        for i in range(len(first) - size + 1):
            run = [key for _, key in first[i : i + size]]
            for j in range(len(second) - size + 1):
                if second[j][0].start >= overlap_end:
                    break
                if [key for _, key in second[j : j + size]] == run:
                    return first[i][0].start, second[j][0].start
        return overlap_start, overlap_start

    def merge(self, results: Sequence[tuple[Chunk, ChunkResult]]) -> Transcript:
        ordered = list(results)
        if not ordered:
            raise ValueError("no chunk results")
        if [chunk.index for chunk, _ in ordered] != list(range(len(ordered))):
            raise ValueError("the chunk indices must be 0 to the number of chunks minus 1, in this order")
        segments: list[TranscriptSegment] = []
        words: list[TranscriptWord] = []
        each_has_words = True
        before_has_words = False
        warnings: list[MergeWarning] = []
        for chunk, result in ordered:
            new_segments = _chunk_segments(chunk, result)
            new_words = _chunk_words(chunk, result)
            if chunk.cut_before is CutKind.OVERLAP:
                overlap_start = chunk.start_s
                overlap_end = overlap_start + chunk.overlap_s
                if not before_has_words:
                    warnings.append(
                        MergeWarning(
                            OVERLAP_KEPT,
                            f"no word times: the text from {overlap_start:.2f} s to {overlap_end:.2f} s "
                            "can be in the transcript two times",
                        )
                    )
                else:
                    end_before, start_after = self._join_times(words, new_words, overlap_start, overlap_end)
                    segments = _trim_end(segments, words, end_before)
                    words = [word for word in words if word.start < end_before]
                    if new_words is not None:
                        new_segments = _trim_start(new_segments, new_words, start_after)
                        new_words = [word for word in new_words if word.start >= start_after]
            segments.extend(new_segments)
            if new_words is None:
                each_has_words = False
                before_has_words = False
            else:
                words.extend(new_words)
                before_has_words = True
        return Transcript(
            text=" ".join(segment.text for segment in segments),
            language=_language(ordered),
            duration_s=ordered[-1][0].end_s,
            segments=tuple(segments),
            words=tuple(words) if each_has_words else None,
            warnings=tuple(warnings),
        )
