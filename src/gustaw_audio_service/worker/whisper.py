"""The engine provider whisper: OpenVINO GenAI WhisperPipeline (DESIGN, section 5.2).

The module imports openvino_genai only in load. The conversion of a result uses the protocols
below; the types of openvino_genai satisfy them, and mypy checks this in load and transcribe.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from gustaw_audio_service.shared import GPU, Audio, Capabilities, ChunkResult, Segment, Word, audio_duration, block_openvino_telemetry
from gustaw_audio_service.worker.engine import EngineProvider

# The OpenVINO property of the folder of the compile cache.
CACHE_DIR_PROPERTY: str = "CACHE_DIR"
# The file of the model folder with the language tokens of the model, in the key LANGUAGE_KEY.
GENERATION_CONFIG_FILE: str = "generation_config.json"
LANGUAGE_KEY: str = "lang_to_id"
# The language codes of Whisper large-v3. They apply if the model folder does not give its languages.
WHISPER_LANGUAGES: frozenset[str] = frozenset(
    (
        "en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no th ur hr bg "
        "lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw gl mr pa si km sn yo so "
        "af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb my bo tl mg as tt haw ln ha ba jw su yue"
    ).split()
)


def pipeline_options(cache_dir: Path | None) -> dict[str, str | bool]:
    """Return the options of the construction of WhisperPipeline.

    word_timestamps must be on at the construction, else generate gives no word times.
    CACHE_DIR is in the options only with a cache folder.
    """
    options: dict[str, str | bool] = {"word_timestamps": True}
    if cache_dir is not None:
        options[CACHE_DIR_PROPERTY] = str(cache_dir)
    return options


class WhisperChunkLike(Protocol):
    """A segment of a result: WhisperDecodedResultChunk."""

    @property
    def start_ts(self) -> float: ...

    @property
    def end_ts(self) -> float: ...

    @property
    def text(self) -> str: ...


class WhisperWordLike(Protocol):
    """A word of a result: WhisperWordTiming."""

    @property
    def start_ts(self) -> float: ...

    @property
    def end_ts(self) -> float: ...

    @property
    def word(self) -> str: ...


class WhisperResultLike(Protocol):
    """A result of generate: WhisperDecodedResults."""

    @property
    def texts(self) -> list[str]: ...

    @property
    def language(self) -> str: ...

    @property
    def chunks(self) -> Sequence[WhisperChunkLike] | None: ...

    @property
    def words(self) -> Sequence[WhisperWordLike] | None: ...


class WhisperPipelineLike(Protocol):
    """The function of WhisperPipeline that the provider uses."""

    def generate(self, raw_speech_input: Sequence[float], **kwargs: str | bool) -> WhisperResultLike: ...


def language_token(language: str) -> str:
    """Return the language token of Whisper for an ISO 639-1 code, e.g. <|pl|> for pl."""
    return f"<|{language}|>"


def language_code(value: str) -> str | None:
    """Return the ISO 639-1 code of a detected language, e.g. pl for <|pl|> or pl. Return None if empty."""
    code = value.strip().removeprefix("<|").removesuffix("|>").strip()
    return code or None


def model_languages(model_dir: Path) -> frozenset[str]:
    """Return the language codes of the tokens in LANGUAGE_KEY of GENERATION_CONFIG_FILE of the model folder.

    Return WHISPER_LANGUAGES if the file cannot be read or has no language tokens.
    """
    try:
        data: object = json.loads((model_dir / GENERATION_CONFIG_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return WHISPER_LANGUAGES
    tokens = data.get(LANGUAGE_KEY) if isinstance(data, dict) else None
    if not isinstance(tokens, dict):
        return WHISPER_LANGUAGES
    codes = {language_code(token) for token in tokens if isinstance(token, str)}
    result = frozenset(code for code in codes if code is not None)
    return result or WHISPER_LANGUAGES


def generate_options(language: str | None, prompt: str | None) -> dict[str, str | bool]:
    """Return the keyword arguments of one call of generate."""
    options: dict[str, str | bool] = {"return_timestamps": True, "word_timestamps": True, "task": "transcribe"}
    if language:
        options["language"] = language_token(language)
    if prompt:
        options["hotwords"] = prompt
    return options


def _clamp(value: float, duration: float) -> float:
    return min(max(value, 0.0), duration)


def convert_result(result: WhisperResultLike, duration: float, language: str | None) -> ChunkResult:
    """Make a chunk result from a result of generate.

    The text is the first text of the result. Each text has no white space at its start and end.
    The times are clamped to the chunk: 0 to duration. A segment end before its start (an open
    last segment) becomes duration. Without segments, one segment covers the chunk, if the text
    is not empty. The language is the detected language, else the given language.
    """
    text = result.texts[0].strip() if result.texts else ""
    segments: list[Segment] = []
    if result.chunks:
        for chunk in result.chunks:
            start = _clamp(chunk.start_ts, duration)
            end = _clamp(chunk.end_ts, duration) if chunk.end_ts >= chunk.start_ts else duration
            segments.append(Segment(start=start, end=end, text=chunk.text.strip()))
    elif text:
        segments.append(Segment(start=0.0, end=duration, text=text))
    words: tuple[Word, ...] | None = None
    if result.words is not None:
        words = tuple(
            Word(
                start=_clamp(item.start_ts, duration),
                end=_clamp(max(item.end_ts, item.start_ts), duration),
                word=item.word.strip(),
            )
            for item in result.words
        )
    return ChunkResult(
        text=text,
        language=language_code(result.language) or language,
        segments=tuple(segments),
        words=words,
    )


class WhisperProvider(EngineProvider):
    """Whisper with OpenVINO GenAI on the GPU. It detects the language and accepts a prompt."""

    _CAPABILITIES = Capabilities(language_detection=True, prompt=True, word_times=True)

    def __init__(self, pipeline: WhisperPipelineLike | None = None) -> None:
        """pipeline is a loaded pipeline, e.g. a test double. Without it, load makes one."""
        self._pipeline: WhisperPipelineLike | None = pipeline

    @classmethod
    def backends(cls) -> frozenset[str]:
        return frozenset({GPU})

    @classmethod
    def chunk_limit_s(cls) -> float | None:
        # The provider sets no limit: max_chunk_s of the model limits the chunks.
        return None

    @property
    def capabilities(self) -> Capabilities:
        return self._CAPABILITIES

    def languages(self, model_dir: Path) -> frozenset[str] | None:
        return model_languages(model_dir)

    def load(self, model_dir: Path, backend: str, cache_dir: Path | None) -> None:
        # Import here: the import of openvino_genai is slow, and the main process does not need it.
        # Block the telemetry of openvino first: it forks the worker and sends data.
        block_openvino_telemetry()
        import openvino_genai

        options = pipeline_options(cache_dir)
        # The assignment makes mypy check that WhisperPipeline satisfies WhisperPipelineLike.
        self._pipeline = openvino_genai.WhisperPipeline(str(model_dir), backend, **options)

    def transcribe(self, audio: Audio, language: str | None, prompt: str | None) -> ChunkResult:
        pipeline = self._pipeline
        if pipeline is None:
            raise RuntimeError("the model is not loaded")
        samples: list[float] = audio.tolist()
        result = pipeline.generate(samples, **generate_options(language, prompt))
        return convert_result(result, audio_duration(audio), language)

