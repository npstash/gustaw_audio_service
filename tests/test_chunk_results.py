"""Unit tests of the repetition check and of the merge of a combined configuration (DESIGN, section 6.1.4)."""

import pytest

from gustaw_audio_service.main.chunk_results import (
    RepetitionRule,
    combine_results,
    guard_gaps,
    has_repetition,
    remove_repetitions,
    remove_tokens,
)
from gustaw_audio_service.shared import ChunkResult, Segment, Word

# REPEAT_WORDS (6) and REPEAT_MAX (3) of DESIGN, section 12.
RULE: RepetitionRule = RepetitionRule(6, 3)
# GUARD_GAP (1 s) of DESIGN, section 12.
GAP_S: float = 1.0
PHRASE: tuple[str, ...] = ("to", "jest", "bardzo", "długie", "zdanie", "testowe")


def _words(texts: list[str], start: float = 0.0, step: float = 0.5) -> tuple[Word, ...]:
    """Return one word of step seconds for each text, one after the other from start."""
    return tuple(Word(start + index * step, start + (index + 1) * step, text) for index, text in enumerate(texts))


def _result(words: tuple[Word, ...], segments: tuple[Segment, ...] | None = None, language: str | None = "pl") -> ChunkResult:
    """Return a result with the words; without segments, one segment for each word."""
    if segments is None:
        segments = tuple(Segment(word.start, word.end, word.word) for word in words)
    return ChunkResult(" ".join(word.word for word in words), language, segments, words)


def test_a_phrase_over_repeat_max_keeps_only_its_first_occurrence() -> None:
    texts = ["Start.", *PHRASE * 5, "koniec"]
    words = _words(texts)
    # Two segments: the first holds the start and two occurrences, the second the rest.
    split = 1 + 2 * len(PHRASE)
    segments = (
        Segment(0.0, words[split].start, " ".join(texts[:split])),
        Segment(words[split].start, words[-1].end, " ".join(texts[split:])),
    )
    result = _result(words, segments)
    assert has_repetition(result, RULE)
    cleaned = remove_repetitions(result, RULE)
    expected = ["Start.", *PHRASE, "koniec"]
    assert cleaned.words is not None
    assert [word.word for word in cleaned.words] == expected
    # The kept words keep their times.
    assert cleaned.words[1] == words[1] and cleaned.words[-1] == words[-1]
    assert [segment.text for segment in cleaned.segments] == [" ".join(expected[:7]), "koniec"]
    assert cleaned.segments[1].start == segments[1].start
    assert cleaned.text == " ".join(expected)
    assert cleaned.language == "pl"


def test_a_phrase_with_repeat_max_occurrences_is_no_repetition() -> None:
    result = _result(_words(list(PHRASE * 3)))
    assert not has_repetition(result, RULE)
    assert remove_repetitions(result, RULE) is result


def test_overlapping_occurrences_count_once() -> None:
    # Nine equal words hold the phrase of six words at four places, but only once with no overlap.
    nine = _result(_words(["tak"] * 9))
    assert not has_repetition(nine, RULE)
    # 24 equal words hold four occurrences with no overlap: the first six words stay.
    many = remove_repetitions(_result(_words(["tak"] * 24)), RULE)
    assert many.words is not None and [word.word for word in many.words] == ["tak"] * 6


def test_the_check_uses_normalized_words_and_skips_punctuation() -> None:
    texts: list[str] = []
    for index in range(4):
        occurrence = [word.upper() if index % 2 else word for word in PHRASE]
        occurrence[-1] += "," if index % 2 else "."
        texts.extend([*occurrence, "—"])
    cleaned = remove_repetitions(_result(_words(texts)), RULE)
    assert cleaned.words is not None
    # The token of only punctuation after the first occurrence stays; the ones in the removed occurrences go.
    assert [word.word for word in cleaned.words] == [*PHRASE[:-1], "testowe.", "—"]


def test_two_repeated_phrases_are_both_removed() -> None:
    other = ("a", "b", "c", "d", "e", "f")
    cleaned = remove_repetitions(_result(_words(list(PHRASE * 4 + other * 4))), RULE)
    assert cleaned.words is not None
    assert [word.word for word in cleaned.words] == [*PHRASE, *other]


def test_without_word_times_the_check_uses_the_texts_of_the_segments() -> None:
    first = " ".join(PHRASE * 2)
    second = " ".join(PHRASE * 3) + " koniec"
    result = ChunkResult(f"{first} {second}", "pl", (Segment(0.0, 5.0, first), Segment(5.0, 10.0, second)), None)
    cleaned = remove_repetitions(result, RULE)
    assert cleaned.words is None
    assert [segment.text for segment in cleaned.segments] == [" ".join(PHRASE), "koniec"]
    assert cleaned.text == " ".join(PHRASE) + " koniec"
    # Without segments and words, the check uses the text.
    plain = ChunkResult(" ".join(PHRASE * 4), None, (), None)
    assert remove_repetitions(plain, RULE).text == " ".join(PHRASE)


def test_remove_tokens_removes_an_empty_segment_and_keeps_the_others() -> None:
    words = _words(["a", "b", "c"])
    segments = (Segment(0.0, 1.0, "a b"), Segment(1.0, 1.5, "C!"))
    result = _result(words, segments)
    assert remove_tokens(result, []) is result
    cleaned = remove_tokens(result, [2])
    assert cleaned.segments == (segments[0],)
    assert cleaned.text == "a b"
    assert cleaned.words == words[:2]


def test_a_rule_needs_at_least_one_word_and_one_occurrence() -> None:
    for words, maximum in ((0, 3), (6, 0)):
        with pytest.raises(ValueError):
            RepetitionRule(words, maximum)


def test_guard_gaps_include_the_start_and_the_end_of_the_chunk() -> None:
    words = (Word(1.5, 2.0, "a"), Word(2.5, 3.0, "b"), Word(4.0, 4.4, "c"))
    assert guard_gaps(words, 6.0, GAP_S) == [(0.0, 1.5), (3.0, 4.0), (4.4, 6.0)]
    # A gap shorter than GUARD_GAP is no gap.
    assert guard_gaps(words, 5.3, GAP_S) == [(0.0, 1.5), (3.0, 4.0)]
    # A guard with no word gives the full chunk.
    assert guard_gaps((), 6.0, GAP_S) == [(0.0, 6.0)]
    assert guard_gaps((), 0.5, GAP_S) == []


def test_combine_removes_the_primary_words_in_the_gaps_of_the_guard() -> None:
    primary_words = (
        Word(0.1, 0.5, "Dziękuję"),
        Word(1.6, 1.9, "dzień"),
        Word(2.1, 2.4, "dobry,"),
        Word(2.5, 2.9, "panie"),
        Word(3.1, 3.5, "napisy"),
        Word(3.6, 3.9, "zrobione"),
        Word(4.1, 4.3, "Adam."),
        Word(5.0, 5.8, "Amen."),
    )
    segments = (
        Segment(0.0, 0.5, "Dziękuję"),
        Segment(1.5, 3.0, "Dzień dobry, panie"),
        Segment(3.0, 4.5, "napisy zrobione Adam."),
        Segment(5.0, 6.0, "Amen."),
    )
    primary = _result(primary_words, segments, "pl")
    guard = _result((Word(1.5, 2.0, "dzień"), Word(2.0, 2.4, "dobry"), Word(2.5, 3.0, "panie"), Word(4.0, 4.4, "adam")), language=None)
    merged = combine_results(primary, guard, 6.0, RULE, GAP_S)
    assert merged.words is not None
    assert [word.word for word in merged.words] == ["dzień", "dobry,", "panie", "Adam."]
    assert [segment.text for segment in merged.segments] == ["Dzień dobry, panie", "Adam."]
    assert merged.text == "Dzień dobry, panie Adam."
    assert merged.language == "pl"


def test_combine_replaces_a_primary_with_a_repetition_by_the_guard() -> None:
    primary = _result(_words(list(PHRASE * 4)), language="pl")
    guard = _result(_words(list(PHRASE)), language=None)
    merged = combine_results(primary, guard, 30.0, RULE, GAP_S)
    assert (merged.text, merged.segments, merged.words) == (guard.text, guard.segments, guard.words)
    assert merged.language == "pl"


def test_combine_without_word_times_keeps_the_primary() -> None:
    primary = _result(_words(["a", "b"], start=3.0))
    no_words = ChunkResult("x", None, (Segment(0.0, 1.0, "x"),), None)
    assert combine_results(primary, no_words, 6.0, RULE, GAP_S) is primary
    primary_without = ChunkResult("a b", "pl", (Segment(3.0, 4.0, "a b"),), None)
    assert combine_results(primary_without, _result(()), 6.0, RULE, GAP_S) is primary_without
