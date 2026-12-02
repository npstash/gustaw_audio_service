"""Tests of the merger with chunk results that the tests make."""

import pytest

from gustaw_audio_service.main.chunks import Chunk, CutKind
from gustaw_audio_service.main.merger import (
    OVERLAP_KEPT,
    OverlapMerger,
    Transcript,
    TranscriptSegment,
    TranscriptWord,
    normalize_word,
)
from gustaw_audio_service.main.splitter import seconds_to_samples
from gustaw_audio_service.shared import ChunkResult, Segment, Word

MIN_MATCH: int = 2


def _chunk(index: int, start_s: float, end_s: float, overlap_s: float = 0.0) -> Chunk:
    if index == 0:
        kind = CutKind.NONE
    else:
        kind = CutKind.OVERLAP if overlap_s else CutKind.SILENCE
    return Chunk(index, seconds_to_samples(start_s), seconds_to_samples(end_s), seconds_to_samples(overlap_s), kind)


def _result(
    words: list[tuple[float, float, str]], language: str | None = "pl", with_words: bool = True
) -> ChunkResult:
    """Return a result with one segment for the words, from the start of the first to the end of the last word."""
    text = " ".join(word for _, _, word in words)
    segments = (Segment(words[0][0], words[-1][1], text),) if words else ()
    times = tuple(Word(start, end, word) for start, end, word in words) if with_words else None
    return ChunkResult(text=text, language=language, segments=segments, words=times)


def _merge(*items: tuple[Chunk, ChunkResult]) -> Transcript:
    return OverlapMerger(MIN_MATCH).merge(list(items))


def test_normalize_word_removes_case_and_punctuation() -> None:
    assert normalize_word(" Dzień,") == "dzień"
    assert normalize_word("„Tak!”") == "tak"
    assert normalize_word("...") == ""


def test_after_a_silence_cut_the_texts_join_and_the_times_shift() -> None:
    first = (_chunk(0, 0.0, 20.0), _result([(1.0, 1.5, "Ala"), (1.6, 2.0, "ma")]))
    second = (_chunk(1, 20.0, 35.0), _result([(0.5, 1.0, "kota.")]))
    transcript = _merge(first, second)
    assert transcript.text == "Ala ma kota."
    assert transcript.segments == (
        TranscriptSegment(1.0, 2.0, "Ala ma", "pl"),
        TranscriptSegment(20.5, 21.0, "kota.", "pl"),
    )
    assert transcript.words == (
        TranscriptWord(1.0, 1.5, "Ala"),
        TranscriptWord(1.6, 2.0, "ma"),
        TranscriptWord(20.5, 21.0, "kota."),
    )
    assert transcript.duration_s == 35.0
    assert transcript.warnings == ()


def test_after_an_overlap_cut_the_texts_join_at_the_first_match() -> None:
    # The first chunk ends at 30 s. The second starts at 26 s: the overlap is 26 s to 30 s.
    first = _result(
        [(24.0, 25.0, "one"), (25.5, 26.4, "two"), (26.5, 27.0, "three"), (27.2, 28.0, "four"), (28.5, 29.9, "fi")]
    )
    # The second chunk heard "two" only in part, and says "Three, four" with other case and punctuation.
    second = _result([(0.0, 0.3, "o"), (0.5, 1.0, "Three,"), (1.2, 2.0, "four"), (2.5, 3.0, "five"), (3.5, 4.0, "six")])
    transcript = _merge((_chunk(0, 0.0, 30.0), first), (_chunk(1, 26.0, 56.0, 4.0), second))
    # "two" ends after the start of the overlap, but "o" does not match it. The match is "three four".
    assert transcript.text == "one two Three, four five six"
    assert transcript.segments == (
        TranscriptSegment(24.0, 26.5, "one two", "pl"),
        TranscriptSegment(26.5, 30.0, "Three, four five six", "pl"),
    )
    assert transcript.words is not None
    assert [word.word for word in transcript.words] == ["one", "two", "Three,", "four", "five", "six"]
    assert transcript.warnings == ()


def test_a_match_after_the_end_of_the_overlap_is_not_used() -> None:
    first = _result([(27.0, 27.5, "a"), (27.6, 28.0, "b")])
    # "a b" is in the second chunk only from 5 s, after the end of the overlap at 4 s.
    second = _result([(0.2, 1.0, "x"), (5.0, 5.5, "a"), (5.6, 6.0, "b")])
    transcript = _merge((_chunk(0, 0.0, 30.0), first), (_chunk(1, 26.0, 56.0, 4.0), second))
    assert transcript.text == "x a b"


def test_without_a_match_the_join_is_at_the_start_of_the_overlap() -> None:
    first = _result([(20.0, 21.0, "before"), (25.0, 26.5, "across"), (27.0, 28.0, "inside")])
    second = _result([(0.2, 1.0, "other"), (1.5, 2.0, "words")])
    transcript = _merge((_chunk(0, 0.0, 30.0), first), (_chunk(1, 26.0, 50.0, 4.0), second))
    # The first chunk keeps the words that start before 26 s. The second chunk keeps all its words.
    assert transcript.text == "before across other words"
    assert transcript.segments == (
        TranscriptSegment(20.0, 26.0, "before across", "pl"),
        TranscriptSegment(26.2, 28.0, "other words", "pl"),
    )
    assert transcript.warnings == ()


def test_without_word_times_of_the_second_chunk_the_join_is_at_the_start_of_the_overlap() -> None:
    first = _result([(20.0, 21.0, "before"), (27.0, 28.0, "inside")])
    second = _result([(0.2, 1.0, "inside"), (1.5, 2.0, "after")], with_words=False)
    transcript = _merge((_chunk(0, 0.0, 30.0), first), (_chunk(1, 26.0, 50.0, 4.0), second))
    assert transcript.text == "before inside after"
    assert transcript.words is None
    assert transcript.warnings == ()


def test_without_word_times_of_the_first_chunk_both_texts_stay_with_a_warning() -> None:
    first = _result([(20.0, 21.0, "before"), (27.0, 28.0, "inside")], with_words=False)
    second = _result([(0.2, 1.0, "inside"), (1.5, 2.0, "after")])
    transcript = _merge((_chunk(0, 0.0, 30.0), first), (_chunk(1, 26.0, 50.0, 4.0), second))
    assert transcript.text == "before inside inside after"
    assert transcript.words is None
    assert len(transcript.warnings) == 1
    assert transcript.warnings[0].code == OVERLAP_KEPT
    assert "26.00 s to 30.00 s" in transcript.warnings[0].message


def test_a_result_with_text_and_no_segments_gets_one_segment_for_the_chunk() -> None:
    result = ChunkResult(text=" hello ", language=None, segments=(), words=None)
    transcript = _merge((_chunk(0, 0.0, 10.0), result))
    assert transcript.segments == (TranscriptSegment(0.0, 10.0, "hello", None),)
    assert transcript.text == "hello"
    assert transcript.language is None


def test_each_segment_has_the_language_of_its_chunk_and_the_result_the_language_with_most_audio() -> None:
    # pl: 20 s. en: 10 s, then 20 s with an overlap of 4 s: 26 s.
    results = [
        (_chunk(0, 0.0, 20.0), _result([(1.0, 2.0, "tak")], "pl")),
        (_chunk(1, 20.0, 30.0), _result([(1.0, 2.0, "yes")], "en")),
        (_chunk(2, 26.0, 46.0, 4.0), _result([(5.0, 6.0, "no")], "en")),
    ]
    transcript = OverlapMerger(MIN_MATCH).merge(results)
    assert [segment.language for segment in transcript.segments] == ["pl", "en", "en"]
    assert transcript.language == "en"


def test_the_language_count_leaves_out_the_overlaps() -> None:
    # pl: 22 s. en: 8 s + 18 s = 26 s with the overlap, 22 s without it: the first language in audio order wins the tie.
    results = [
        (_chunk(0, 0.0, 22.0), _result([(1.0, 2.0, "tak")], "pl")),
        (_chunk(1, 22.0, 30.0), _result([(1.0, 2.0, "yes")], "en")),
        (_chunk(2, 26.0, 44.0, 4.0), _result([(5.0, 6.0, "no")], "en")),
    ]
    assert OverlapMerger(MIN_MATCH).merge(results).language == "pl"
    # 0.1 s more of en wins.
    results[2] = (_chunk(2, 26.0, 44.1, 4.0), _result([(5.0, 6.0, "no")], "en"))
    assert OverlapMerger(MIN_MATCH).merge(results).language == "en"


def test_merge_rejects_missing_chunks() -> None:
    merger = OverlapMerger(MIN_MATCH)
    with pytest.raises(ValueError):
        merger.merge([])
    with pytest.raises(ValueError):
        merger.merge([(_chunk(1, 20.0, 30.0), _result([(1.0, 2.0, "a")]))])
    with pytest.raises(ValueError):
        OverlapMerger(0)


def test_merge_rejects_chunks_out_of_order() -> None:
    first = (_chunk(0, 0.0, 20.0), _result([(1.0, 1.5, "Ala")]))
    second = (_chunk(1, 20.0, 35.0), _result([(0.5, 1.0, "kota.")]))
    with pytest.raises(ValueError, match="in this order"):
        _merge(second, first)
