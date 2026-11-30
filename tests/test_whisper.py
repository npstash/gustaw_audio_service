"""Tests of the engine provider whisper with fake result objects of openvino_genai. No test loads a model."""

import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy
import pytest

from gustaw_audio_service.shared import SAMPLE_RATE, Segment, Word
from gustaw_audio_service.worker.registry import ENGINE_PROVIDERS, engine_factory
from gustaw_audio_service.worker.whisper import (
    WhisperProvider,
    WhisperResultLike,
    convert_result,
    generate_options,
    language_code,
    language_token,
)


@dataclass(frozen=True)
class FakeChunk:
    start_ts: float
    end_ts: float
    text: str


@dataclass(frozen=True)
class FakeWord:
    start_ts: float
    end_ts: float
    word: str


@dataclass(frozen=True)
class FakeResult:
    texts: list[str]
    language: str
    chunks: Sequence[FakeChunk] | None
    words: Sequence[FakeWord] | None


@dataclass
class FakePipeline:
    """Record each call of generate and return one result."""

    result: FakeResult
    calls: list[tuple[int, dict[str, str | bool]]] = field(default_factory=list)

    def generate(self, raw_speech_input: Sequence[float], **kwargs: str | bool) -> WhisperResultLike:
        self.calls.append((len(raw_speech_input), dict(kwargs)))
        return self.result


def _result() -> FakeResult:
    return FakeResult(
        texts=[" Dzień dobry, Gustaw."],
        language="<|pl|>",
        chunks=[FakeChunk(0.0, 1.2, " Dzień dobry,"), FakeChunk(1.2, -1.0, " Gustaw.")],
        words=[FakeWord(0.0, 0.5, " Dzień"), FakeWord(0.5, 1.2, " dobry,"), FakeWord(1.3, 2.5, " Gustaw.")],
    )


def test_convert_result_strips_the_texts_and_clamps_the_times() -> None:
    result = convert_result(_result(), duration=2.0, language=None)
    assert result.text == "Dzień dobry, Gustaw."
    assert result.language == "pl"
    # The open end of the last segment becomes the end of the chunk.
    assert result.segments == (Segment(0.0, 1.2, "Dzień dobry,"), Segment(1.2, 2.0, "Gustaw."))
    # A word end after the chunk end becomes the chunk end.
    assert result.words == (Word(0.0, 0.5, "Dzień"), Word(0.5, 1.2, "dobry,"), Word(1.3, 2.0, "Gustaw."))


@pytest.mark.parametrize("chunks", [None, []], ids=["none", "empty"])
def test_convert_result_without_times_has_one_segment_and_no_words(chunks: Sequence[FakeChunk] | None) -> None:
    result = convert_result(FakeResult(texts=[" Tak."], language="", chunks=chunks, words=None), 3.0, "pl")
    assert result.segments == (Segment(0.0, 3.0, "Tak."),)
    assert result.words is None
    # No detected language: the given language.
    assert result.language == "pl"


def test_convert_result_of_no_text_is_empty() -> None:
    result = convert_result(FakeResult(texts=[], language="", chunks=None, words=[]), 1.0, None)
    assert (result.text, result.language, result.segments, result.words) == ("", None, (), ())


def test_language_token_and_code() -> None:
    assert language_token("pl") == "<|pl|>"
    assert language_code("<|en|>") == "en"
    assert language_code("de") == "de"
    assert language_code(" ") is None


def test_generate_options_ask_for_times_and_pass_language_and_prompt() -> None:
    assert generate_options(None, None) == {"return_timestamps": True, "word_timestamps": True, "task": "transcribe"}
    assert generate_options("pl", "Gustaw, NUC") == {
        "return_timestamps": True,
        "word_timestamps": True,
        "task": "transcribe",
        "language": "<|pl|>",
        "hotwords": "Gustaw, NUC",
    }


def test_transcribe_calls_generate_with_the_samples() -> None:
    pipeline = FakePipeline(_result())
    provider = WhisperProvider(pipeline)
    result = provider.transcribe(numpy.zeros(2 * SAMPLE_RATE, dtype=numpy.float32), "pl", "Gustaw")
    assert pipeline.calls == [(2 * SAMPLE_RATE, generate_options("pl", "Gustaw"))]
    assert result.text == "Dzień dobry, Gustaw."
    assert provider.capabilities.names() == ("language_detection", "prompt", "word_times")


def test_transcribe_before_load_raises() -> None:
    with pytest.raises(RuntimeError, match="not loaded"):
        WhisperProvider().transcribe(numpy.zeros(10, dtype=numpy.float32), None, None)


def test_registry_has_whisper() -> None:
    assert engine_factory("whisper") is WhisperProvider
    assert set(ENGINE_PROVIDERS) == {"whisper"}


def test_the_main_process_modules_do_not_import_openvino() -> None:
    code = (
        "import sys, gustaw_audio_service.main.process_pool, gustaw_audio_service.worker.registry; "
        "print(sorted(name for name in sys.modules if name.startswith('openvino')))"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"
