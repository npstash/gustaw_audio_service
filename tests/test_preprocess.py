"""Unit tests of the preprocessing of a chunk: the speech parts, the joined audio and the time map (DESIGN, section 6.1.4)."""

import numpy
import pytest

from gustaw_audio_service.main.chunks import Chunk, CutKind
from gustaw_audio_service.main.preprocess import EMPTY_RESULT, TimeMap, chunk_speech, join, shift
from gustaw_audio_service.main.vad import Speech
from gustaw_audio_service.shared import SAMPLE_RATE, ChunkResult, Segment, Word

# A chunk from sample 1000 to sample 5000 of the audio, after a cut at a silence.
CHUNK: Chunk = Chunk(1, 1000, 5000, 0, CutKind.SILENCE)


def _s(samples: int) -> float:
    return samples / SAMPLE_RATE


def _samples(seconds: float) -> int:
    return round(seconds * SAMPLE_RATE)


def test_chunk_speech_keeps_the_parts_in_the_chunk_with_the_margin() -> None:
    speech = (Speech(0, 900), Speech(800, 1200), Speech(2000, 2100), Speech(3000, 3100), Speech(4950, 6000))
    # A part before the chunk has no effect; a part across the start of the chunk starts at the chunk start.
    assert chunk_speech(speech[:1], CHUNK, 300) == ()
    assert chunk_speech(speech, CHUNK, 0) == (
        Speech(0, 200),
        Speech(1000, 1100),
        Speech(2000, 2100),
        Speech(3950, 4000),
    )
    # The margin of 100 samples: the parts stay inside the chunk.
    assert chunk_speech(speech, CHUNK, 100) == (
        Speech(0, 300),
        Speech(900, 1200),
        Speech(1900, 2200),
        Speech(3850, 4000),
    )
    # A margin of 400 samples makes the first two parts touch: they become one part. The third one stays apart.
    assert chunk_speech(speech[1:4], CHUNK, 400) == (Speech(0, 1500), Speech(1600, 2500))


def test_chunk_speech_joins_parts_that_only_touch() -> None:
    speech = (Speech(1100, 1200), Speech(1300, 1400))
    assert chunk_speech(speech, CHUNK, 50) == (Speech(50, 450),)
    assert chunk_speech(speech, CHUNK, 49) == (Speech(51, 249), Speech(251, 449))


def test_shift_moves_each_part() -> None:
    assert shift((Speech(0, 10), Speech(20, 30)), 1000) == (Speech(1000, 1010), Speech(1020, 1030))


def test_join_gives_the_parts_with_no_gap_and_the_time_map() -> None:
    audio = numpy.arange(4000, dtype=numpy.float32)
    joined, time_map = join(audio, (Speech(0, 200), Speech(1000, 1100), Speech(3950, 4000)))
    assert joined.dtype == numpy.float32
    assert joined.tolist() == [*range(0, 200), *range(1000, 1100), *range(3950, 4000)]
    assert time_map == TimeMap((0, 200, 300), (0, 1000, 3950), (200, 100, 50))
    with pytest.raises(ValueError):
        join(audio, ())


def test_the_time_map_gives_a_start_at_a_join_to_the_next_part_and_an_end_to_the_part_before() -> None:
    time_map = TimeMap((0, 200, 300), (0, 1000, 3950), (200, 100, 50))
    assert _samples(time_map.start_s(_s(150))) == 150
    assert _samples(time_map.start_s(_s(200))) == 1000
    assert _samples(time_map.end_s(_s(200))) == 200
    assert _samples(time_map.start_s(_s(250))) == 1050
    assert _samples(time_map.end_s(_s(300))) == 1100
    assert _samples(time_map.end_s(_s(320))) == 3970
    # A time after the end of the joined audio stays at the end of the last part.
    assert _samples(time_map.start_s(_s(400))) == 4000
    assert _samples(time_map.end_s(_s(400))) == 4000
    with pytest.raises(ValueError):
        TimeMap((), (), ())


def test_apply_maps_each_word_and_each_segment() -> None:
    time_map = TimeMap((0, 200), (0, 1000), (200, 100))
    result = ChunkResult(
        "a b",
        "pl",
        (Segment(0.0, _s(300), "a b"),),
        (Word(_s(10), _s(190), "a"), Word(_s(200), _s(250), "b")),
    )
    mapped = time_map.apply(result)
    assert (mapped.text, mapped.language) == ("a b", "pl")
    assert [(_samples(item.start), _samples(item.end)) for item in mapped.segments] == [(0, 1100)]
    assert mapped.words is not None
    assert [(item.word, _samples(item.start), _samples(item.end)) for item in mapped.words] == [
        ("a", 10, 190),
        ("b", 1000, 1050),
    ]
    no_words = ChunkResult("a", None, (Segment(_s(200), _s(200), "a"),), None)
    mapped = time_map.apply(no_words)
    assert mapped.words is None
    # An end that maps before its start gets the start.
    assert [(_samples(item.start), _samples(item.end)) for item in mapped.segments] == [(1000, 1000)]


def test_the_empty_result_has_word_times_and_no_language() -> None:
    assert EMPTY_RESULT == ChunkResult("", None, (), ())
