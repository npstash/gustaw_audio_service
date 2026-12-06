"""Changes of one chunk result: the repetition check and the merge of a combined configuration (DESIGN, section 6.1.4).

A token is a word of the chunk result: an item of words, or without word times a word of the
text of a segment. The functions remove tokens from the words, the segments and the text. Each
time is in seconds from the start of the chunk.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from gustaw_audio_service.main.merger import normalize_word
from gustaw_audio_service.shared import ChunkResult, Segment, Word


@dataclass(frozen=True)
class RepetitionRule:
    """words is REPEAT_WORDS: the words of a phrase. maximum is REPEAT_MAX: a phrase with more occurrences is a repetition."""

    words: int
    maximum: int

    def __post_init__(self) -> None:
        if self.words < 1 or self.maximum < 1:
            raise ValueError("the repetition rule needs at least one word and one occurrence")


@dataclass(frozen=True)
class _Token:
    """One token. segment is the index of its segment, or None. text is the token as it is in the result."""

    text: str
    key: str
    segment: int | None


def _segment_of(segments: Sequence[Segment], word: Word) -> int | None:
    """Return the index of the segment of the word: the first segment that holds its start, else the nearest one."""
    if not segments:
        return None

    def distance(index: int) -> float:
        segment = segments[index]
        if segment.start <= word.start < segment.end:
            return -1.0
        return max(segment.start - word.start, word.start - segment.end, 0.0)

    return min(range(len(segments)), key=distance)


def _tokens(result: ChunkResult) -> list[_Token]:
    """Return the tokens of the result in their order."""
    if result.words is not None:
        return [
            _Token(word.word.strip(), normalize_word(word.word), _segment_of(result.segments, word))
            for word in result.words
        ]
    if result.segments:
        return [
            _Token(part, normalize_word(part), index)
            for index, segment in enumerate(result.segments)
            for part in segment.text.split()
        ]
    return [_Token(part, normalize_word(part), None) for part in result.text.split()]


def remove_tokens(result: ChunkResult, removed: Collection[int]) -> ChunkResult:
    """Return the result without the tokens of these indices (see _tokens).

    A segment that loses a token gets the text of its other tokens; a segment with no token left
    goes away. The other segments do not change. The text is the texts of the segments, else the
    other tokens, separated by one space.
    """
    if not removed:
        return result
    tokens = _tokens(result)
    changed = {tokens[index].segment for index in removed}
    segments: list[Segment] = []
    for index, segment in enumerate(result.segments):
        if index not in changed:
            segments.append(segment)
            continue
        text = " ".join(
            token.text for position, token in enumerate(tokens) if token.segment == index and position not in removed
        )
        if text:
            segments.append(dataclasses.replace(segment, text=text))
    words = None
    if result.words is not None:
        words = tuple(word for position, word in enumerate(result.words) if position not in removed)
    if result.segments:
        text = " ".join(segment.text.strip() for segment in segments)
    else:
        text = " ".join(token.text for position, token in enumerate(tokens) if position not in removed)
    return ChunkResult(text=text, language=result.language, segments=tuple(segments), words=words)


def _repetition(keys: Sequence[str], rule: RepetitionRule) -> list[int] | None:
    """Return the start of each occurrence after the first one of the first repeated phrase, else None.

    The occurrences of a phrase do not overlap: they count from left to right. A phrase is
    repeated with more than rule.maximum occurrences.
    """
    size = rule.words
    starts: dict[tuple[str, ...], list[int]] = {}
    for position in range(len(keys) - size + 1):
        starts.setdefault(tuple(keys[position : position + size]), []).append(position)
    for position in range(len(keys) - size + 1):
        found = starts[tuple(keys[position : position + size])]
        if found[0] != position:
            continue
        chosen: list[int] = []
        for start in found:
            if not chosen or start >= chosen[-1] + size:
                chosen.append(start)
        if len(chosen) > rule.maximum:
            return chosen[1:]
    return None


def _repetition_tokens(result: ChunkResult, rule: RepetitionRule) -> set[int]:
    """Return the token indices of the occurrences after the first one of the first repeated phrase, or an empty set.

    A token with an empty key, e.g. only punctuation, is not a word of a phrase. It goes with the
    occurrence before it.
    """
    tokens = _tokens(result)
    positions = [index for index, token in enumerate(tokens) if token.key]
    keys = [tokens[index].key for index in positions]
    starts = _repetition(keys, rule)
    if starts is None:
        return set()
    removed: set[int] = set()
    for start in starts:
        after = start + rule.words
        end = positions[after] if after < len(positions) else len(tokens)
        removed.update(range(positions[start], end))
    return removed


def has_repetition(result: ChunkResult, rule: RepetitionRule) -> bool:
    """Return True if a phrase of rule.words normalized words occurs more than rule.maximum times."""
    return bool(_repetition_tokens(result, rule))


def remove_repetitions(result: ChunkResult, rule: RepetitionRule) -> ChunkResult:
    """Return the result with only the first occurrence of each repeated phrase."""
    while True:
        removed = _repetition_tokens(result, rule)
        if not removed:
            return result
        result = remove_tokens(result, removed)


def guard_gaps(words: Sequence[Word], duration_s: float, gap_s: float) -> list[tuple[float, float]]:
    """Return each time range of at least gap_s in the chunk with no word, also at its start and its end."""
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for word in sorted(words, key=lambda item: item.start):
        if word.start - cursor >= gap_s:
            gaps.append((cursor, word.start))
        cursor = max(cursor, word.end)
    if duration_s - cursor >= gap_s:
        gaps.append((cursor, duration_s))
    return gaps


def combine_results(
    primary: ChunkResult, guard: ChunkResult, duration_s: float, rule: RepetitionRule, gap_s: float
) -> ChunkResult:
    """Return the merged chunk result of a combined configuration (DESIGN, section 6.1.4, "Combined configuration").

    A primary result with a repetition gives the guard result. Else the primary words whose middle
    is in a time range of at least gap_s with no guard word go away. Without the word times of
    one of the results, the primary result stays. The language is the language of the primary.
    duration_s is the length of the chunk.
    """
    if has_repetition(primary, rule):
        return dataclasses.replace(guard, language=primary.language)
    if primary.words is None or guard.words is None:
        return primary
    gaps = guard_gaps(guard.words, duration_s, gap_s)
    removed = [
        index
        for index, word in enumerate(primary.words)
        if any(start <= (word.start + word.end) / 2 <= end for start, end in gaps)
    ]
    return remove_tokens(primary, removed)
