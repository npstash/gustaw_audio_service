"""Tests of the engine provider parakeet with a fake joint network and a fake model. No test loads a model."""

import dataclasses
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy
import pytest

from data.make_parakeet_mel_reference import REFERENCE_FILE, reference_signal
from gustaw_audio_service.config import load_config
from gustaw_audio_service.shared import BACKENDS, SAMPLE_RATE, Segment, Word
from gustaw_audio_service.worker.parakeet import (
    ENCODER_FRAMES,
    ENCODER_SIZE,
    PARAKEET_LANGUAGES,
    PARAKEET_MAX_SYMBOLS,
    PARAKEET_WINDOW_S,
    DecoderState,
    Encoded,
    FloatArray,
    ParakeetProvider,
    Token,
    compile_config,
    greedy_decode,
    make_result,
    make_segments,
    make_words,
    read_vocabulary,
)
from gustaw_audio_service.worker.parakeet_features import MEL_BANDS, Features, features, frame_count, reflect_pad

# A small vocabulary: the blank is the last ID. "▁" marks a word start.
VOCABULARY: list[str] = ["▁Dzień", "▁do", "bry", ",", "▁Gu", "staw", ".", "▁Tak", "?", "▁Nie", "!", "▁", "<blk>"]
BLANK: int = len(VOCABULARY) - 1
DURATIONS: int = 5


def _id(piece: str) -> int:
    return VOCABULARY.index(piece)


def _rounded[T: (Word, Segment)](items: Sequence[T]) -> list[T]:
    """Round the times to microseconds: a frame time is not exact in binary floating point."""
    return [dataclasses.replace(item, start=round(item.start, 6), end=round(item.end, 6)) for item in items]


def _logits(token: int, duration: int) -> FloatArray:
    """Return the logits of the joint network that select the token and the duration."""
    result = numpy.zeros(len(VOCABULARY) + DURATIONS, dtype=numpy.float32)
    result[token] = 1.0
    result[len(VOCABULARY) + duration] = 1.0
    return result


@dataclass
class FakeJoint:
    """Give the scripted (token, duration) pairs of each frame in order, then the blank with duration 1.

    The state is the number of calls. Each call is recorded as (frame, token, state).
    """

    script: dict[int, list[tuple[int, int]]]
    calls: list[tuple[int, int, int]] = field(default_factory=list)

    def __call__(self, frame: int, token: int, state: int) -> tuple[FloatArray, int]:
        self.calls.append((frame, token, state))
        steps = self.script.get(frame, [])
        chosen, duration = steps.pop(0) if steps else (BLANK, 1)
        return _logits(chosen, duration), len(self.calls)


# Features.


@pytest.mark.parametrize("samples", [1, 159, 160, SAMPLE_RATE, 30 * SAMPLE_RATE])
def test_features_have_one_frame_for_each_hop(samples: int) -> None:
    audio = numpy.random.default_rng(1).standard_normal(samples).astype(numpy.float32)
    result = features(audio)
    assert result.shape == (1, MEL_BANDS, samples // 160 + 1)
    assert result.shape[2] == frame_count(samples)
    assert result.dtype == numpy.float32
    assert numpy.isfinite(result).all()


def test_reflect_pad_reflects_and_copies_one_sample() -> None:
    signal = numpy.array([1.0, 2.0, 3.0], dtype=numpy.float32)
    assert reflect_pad(signal, 2).tolist() == [3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]
    # A signal shorter than the padding: the reflection repeats.
    assert reflect_pad(signal, 4).tolist() == [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0]
    # One sample has no reflection: the padding samples are copies.
    assert reflect_pad(numpy.array([0.5], dtype=numpy.float32), 3).tolist() == [0.5] * 7


def test_features_have_the_mean_0_and_the_std_1_in_each_band() -> None:
    result = features(reference_signal())[0]
    numpy.testing.assert_allclose(result.mean(axis=1), 0.0, atol=1e-4)
    numpy.testing.assert_allclose(result.std(axis=1, ddof=1), 1.0, atol=1e-3)


def test_features_match_the_nemo_reference() -> None:
    assert REFERENCE_FILE.is_file(), f"{REFERENCE_FILE} is missing: run tests/data/make_parakeet_mel_reference.py"
    reference: Features = numpy.load(REFERENCE_FILE)
    result = features(reference_signal())
    assert result.shape == reference.shape
    difference = numpy.abs(result - reference)
    assert float(difference.mean()) < 0.01
    assert float(numpy.percentile(difference, 99)) < 0.1


# The greedy decode.


def test_greedy_decode_advances_by_the_duration_and_after_a_blank() -> None:
    joint = FakeJoint(
        {
            0: [(_id("▁Tak"), 2)],
            2: [(_id("?"), 0), (BLANK, 0)],
            3: [(BLANK, 3)],
            6: [(_id("▁Nie"), 1)],
        }
    )
    tokens = greedy_decode(joint, 0, frames=8, blank=BLANK)
    assert tokens == [Token(_id("▁Tak"), 0, 2), Token(_id("?"), 2, 0), Token(_id("▁Nie"), 6, 1)]
    # The first token is the blank. A real token is the next token and keeps its state; a blank does not.
    assert joint.calls == [
        (0, BLANK, 0),
        (2, _id("▁Tak"), 1),
        (2, _id("?"), 2),
        (3, _id("?"), 2),
        (6, _id("?"), 2),
        (7, _id("▁Nie"), 5),
    ]


def test_greedy_decode_advances_after_the_maximum_of_symbols() -> None:
    joint = FakeJoint({0: [(_id("bry"), 0)] * 20, 1: [(_id("bry"), 0)] * 20})
    tokens = greedy_decode(joint, 0, frames=2, blank=BLANK)
    assert [token.frame for token in tokens] == [0] * PARAKEET_MAX_SYMBOLS + [1] * PARAKEET_MAX_SYMBOLS
    assert greedy_decode(FakeJoint({0: [(_id("bry"), 0)] * 5}), 0, frames=1, blank=BLANK, max_symbols=3) == [
        Token(_id("bry"), 0, 0)
    ] * 3


def test_greedy_decode_stops_at_the_end_of_the_frames() -> None:
    joint = FakeJoint({0: [(_id("▁do"), 4)]})
    assert greedy_decode(joint, 0, frames=3, blank=BLANK) == [Token(_id("▁do"), 0, 4)]
    assert [call[0] for call in joint.calls] == [0]
    assert greedy_decode(FakeJoint({}), 0, frames=0, blank=BLANK) == []


def test_greedy_decode_rejects_logits_with_no_durations() -> None:
    def joint(frame: int, token: int, state: int) -> tuple[FloatArray, int]:
        return numpy.zeros(len(VOCABULARY), dtype=numpy.float32), state

    with pytest.raises(ValueError, match="no duration"):
        greedy_decode(joint, 0, frames=1, blank=BLANK)


# Words and segments.


def test_words_join_the_tokens_and_end_after_the_duration() -> None:
    tokens = [
        Token(_id("▁Dzień"), 0, 3),
        Token(_id("▁do"), 4, 0),
        Token(_id("bry"), 5, 0),
        Token(_id(","), 5, 2),
    ]
    assert _rounded(make_words(tokens, VOCABULARY, 2.0)) == [
        Word(0.0, 0.24, "Dzień"),
        # The end of the last token: its frame plus its duration.
        Word(0.32, 0.56, "dobry,"),
    ]
    # A duration of 0 gives one frame.
    assert _rounded(make_words([Token(_id("▁Tak"), 2, 0)], VOCABULARY, 2.0)) == [Word(0.16, 0.24, "Tak")]


def test_words_are_limited_to_the_chunk_and_drop_empty_text() -> None:
    tokens = [Token(_id("bry"), 0, 1), Token(_id("▁"), 3, 1), Token(_id("▁Gu"), 10, 0), Token(_id("staw"), 12, 4)]
    words = make_words(tokens, VOCABULARY, 1.0)
    # A first token with no word start also starts a word. The word "▁" has no text.
    assert [word.word for word in words] == ["bry", "Gustaw"]
    assert _rounded(words) == [Word(0.0, 0.08, "bry"), Word(0.8, 1.0, "Gustaw")]


def test_words_drop_the_special_tokens() -> None:
    vocabulary = ["▁Tak", "<unk>", "<|pl|>", "▁nie", "<blk>"]
    tokens = [Token(0, 0, 1), Token(1, 1, 0), Token(2, 2, 1), Token(3, 4, 1)]
    # A special token adds no text and no word. It also does not end the word before it.
    assert _rounded(make_words(tokens, vocabulary, 1.0)) == [Word(0.0, 0.08, "Tak"), Word(0.32, 0.4, "nie")]
    assert make_words([Token(1, 0, 1), Token(2, 1, 1)], vocabulary, 1.0) == []


def test_segments_end_after_a_sentence_end_and_at_the_end_of_the_chunk() -> None:
    words = [
        Word(0.0, 0.3, "Dzień"),
        Word(0.3, 0.6, "dobry."),
        Word(0.7, 0.9, "Tak?"),
        Word(1.0, 1.2, "Nie!"),
        Word(1.3, 1.5, "Gustaw"),
        Word(1.5, 1.6, "tak"),
    ]
    assert make_segments(words) == [
        Segment(0.0, 0.6, "Dzień dobry."),
        Segment(0.7, 0.9, "Tak?"),
        Segment(1.0, 1.2, "Nie!"),
        Segment(1.3, 1.6, "Gustaw tak"),
    ]
    assert make_segments([]) == []


def test_result_has_the_segment_texts_and_the_request_language() -> None:
    tokens = [Token(_id("▁Tak"), 0, 0), Token(_id("."), 0, 2), Token(_id("▁Nie"), 3, 1)]
    result = make_result(tokens, VOCABULARY, 1.0, "pl")
    assert result.text == "Tak. Nie"
    assert result.language == "pl"
    assert [segment.text for segment in result.segments] == ["Tak.", "Nie"]
    assert result.words is not None and [word.word for word in result.words] == ["Tak.", "Nie"]
    empty = make_result([], VOCABULARY, 1.0, None)
    assert (empty.text, empty.language, empty.segments, empty.words) == ("", None, (), ())


def test_read_vocabulary(tmp_path: Path) -> None:
    path = tmp_path / "vocab.txt"
    path.write_text("<unk> 0\n▁a b 1\n<blk> 2\n", encoding="utf-8")
    assert read_vocabulary(path) == ["<unk>", "▁a b", "<blk>"]
    path.write_text("<unk> 0\n<blk> 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="0 to n - 1"):
        read_vocabulary(path)
    path.write_text("<unk>\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected"):
        read_vocabulary(path)


# The provider with a fake model.


@dataclass
class FakeModel:
    """A fake encoder and joint network. Each encoder frame holds its index; the joint network uses FakeJoint."""

    joint_script: dict[int, list[tuple[int, int]]]
    encoded_length: int
    encode_calls: list[tuple[tuple[int, ...], int]] = field(default_factory=list)

    def encode(self, features: Features, length: int) -> Encoded:
        self.encode_calls.append((features.shape, length))
        frames = numpy.tile(numpy.arange(376, dtype=numpy.float32), (ENCODER_SIZE, 1))
        return Encoded(frames=frames, length=self.encoded_length)

    def joint(self, frame: FloatArray, token: int, state: DecoderState) -> tuple[FloatArray, DecoderState]:
        assert frame.shape == (ENCODER_SIZE,)
        steps = self.joint_script.get(int(frame[0]), [])
        chosen, duration = steps.pop(0) if steps else (BLANK, 1)
        return _logits(chosen, duration), state


def test_transcribe_pads_the_features_and_ignores_the_prompt() -> None:
    model = FakeModel({1: [(_id("▁Tak"), 0), (_id("."), 3)], 20: [(_id("▁Nie"), 2)]}, encoded_length=25)
    provider = ParakeetProvider(model, VOCABULARY)
    result = provider.transcribe(numpy.zeros(2 * SAMPLE_RATE, dtype=numpy.float32), "pl", "Gustaw")
    assert model.encode_calls == [((1, MEL_BANDS, ENCODER_FRAMES), 201)]
    assert result.text == "Tak. Nie"
    assert result.language == "pl"
    assert _rounded(result.segments) == [Segment(0.08, 0.32, "Tak."), Segment(1.6, 1.76, "Nie")]
    assert provider.transcribe(numpy.zeros(10, dtype=numpy.float32), None, None).language is None


def test_a_chunk_longer_than_the_window_fails() -> None:
    model = FakeModel({}, encoded_length=1)
    provider = ParakeetProvider(model, VOCABULARY)
    # 30 s gives ENCODER_FRAMES frames; 160 samples more give one frame more.
    provider.transcribe(numpy.zeros(30 * SAMPLE_RATE, dtype=numpy.float32), None, None)
    with pytest.raises(ValueError, match="longer than the parakeet window"):
        provider.transcribe(numpy.zeros(30 * SAMPLE_RATE + 160, dtype=numpy.float32), None, None)
    assert len(model.encode_calls) == 1


def test_compile_config_has_cache_dir_only_with_a_cache_folder(tmp_path: Path) -> None:
    assert compile_config(tmp_path) == {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": str(tmp_path)}
    assert compile_config(None) == {"PERFORMANCE_HINT": "LATENCY"}


def test_transcribe_before_load_raises() -> None:
    with pytest.raises(RuntimeError, match="not loaded"):
        ParakeetProvider().transcribe(numpy.zeros(10, dtype=numpy.float32), None, None)


def test_capabilities_and_languages_need_no_model(tmp_path: Path) -> None:
    provider = ParakeetProvider()
    assert provider.capabilities.names() == ("word_times",)
    assert provider.languages(tmp_path / "missing") == PARAKEET_LANGUAGES
    assert PARAKEET_LANGUAGES == frozenset(
        {"bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it"}
        | {"lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk"}
    )
    assert len(PARAKEET_LANGUAGES) == 25


def test_the_provider_runs_on_each_backend_with_the_parakeet_window_as_chunk_limit() -> None:
    assert ParakeetProvider.backends() == frozenset(BACKENDS)
    assert ParakeetProvider.chunk_limit_s() == PARAKEET_WINDOW_S == 30.0


def test_the_default_configuration_has_the_parakeet_provider() -> None:
    assert load_config().engines["parakeet"].provider is ParakeetProvider


def test_the_parakeet_module_does_not_import_openvino() -> None:
    code = (
        "import pathlib, sys, numpy; "
        "from gustaw_audio_service.worker.parakeet import ParakeetProvider; "
        "from gustaw_audio_service.worker.parakeet_features import features; "
        "ParakeetProvider().languages(pathlib.Path('.')); features(numpy.zeros(1600, dtype=numpy.float32)); "
        "print(sorted(name for name in sys.modules if name.startswith('openvino')))"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"
