"""Tests of the engine provider whisper with fake result objects of openvino_genai. No test loads a model."""

import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy
import pytest

from gustaw_audio_service.config import load_config
from gustaw_audio_service.shared import GPU, SAMPLE_RATE, Segment, Word
from gustaw_audio_service.worker.whisper import (
    GENERATION_CONFIG_FILE,
    WHISPER_LANGUAGES,
    WhisperProvider,
    WhisperResultLike,
    convert_result,
    generate_options,
    language_code,
    language_token,
    pipeline_options,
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


def test_pipeline_options_have_cache_dir_only_with_a_cache_folder(tmp_path: Path) -> None:
    assert pipeline_options(tmp_path) == {"word_timestamps": True, "CACHE_DIR": str(tmp_path)}
    assert pipeline_options(None) == {"word_timestamps": True}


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


def test_the_provider_runs_only_on_the_gpu_with_no_chunk_limit() -> None:
    assert WhisperProvider.backends() == frozenset({GPU})
    assert WhisperProvider.chunk_limit_s() is None


def test_the_default_configuration_has_the_whisper_provider() -> None:
    assert load_config().engines["whisper"].provider is WhisperProvider


def test_the_main_process_modules_do_not_import_openvino() -> None:
    code = (
        "import pathlib, sys, gustaw_audio_service.main.server, gustaw_audio_service.config; "
        "gustaw_audio_service.config.load_config(); "
        "from gustaw_audio_service.worker.whisper import WhisperProvider; "
        "WhisperProvider().languages(pathlib.Path('.')); "
        "print(sorted(name for name in sys.modules if name.startswith('openvino')))"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"


def test_languages_come_from_the_generation_config_of_the_model(tmp_path: Path) -> None:
    (tmp_path / GENERATION_CONFIG_FILE).write_text(
        json.dumps({"lang_to_id": {"<|en|>": 50259, "<|pl|>": 50269, "<|haw|>": 50352}}), encoding="utf-8"
    )
    assert WhisperProvider().languages(tmp_path) == frozenset({"en", "pl", "haw"})


@pytest.mark.parametrize("content", [None, "not json", "[]", '{"lang_to_id": []}', '{"lang_to_id": {}}', "{}"])
def test_languages_fall_back_to_the_whisper_list(tmp_path: Path, content: str | None) -> None:
    if content is not None:
        (tmp_path / GENERATION_CONFIG_FILE).write_text(content, encoding="utf-8")
    assert WhisperProvider().languages(tmp_path) == WHISPER_LANGUAGES
    assert len(WHISPER_LANGUAGES) == 100
    assert {"en", "pl", "de", "yue"} <= WHISPER_LANGUAGES
