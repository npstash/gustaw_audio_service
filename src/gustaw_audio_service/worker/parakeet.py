"""The engine provider parakeet: Parakeet TDT 0.6b v3 with OpenVINO (DESIGN, section 5.2).

The model is the ONNX export of istupakov/parakeet-tdt-0.6b-v3-onnx: an encoder, a decoder with
the joint network, and the vocabulary. The module imports openvino only in load. Before the
import, load blocks the telemetry of openvino. The greedy decode, the words and the segments
are pure functions: the unit tests run them with no model.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy
import numpy.typing

from gustaw_audio_service.shared import (
    GPU,
    NPU,
    SAMPLE_RATE,
    Audio,
    Capabilities,
    ChunkResult,
    Segment,
    Word,
    audio_duration,
    block_openvino_telemetry,
)
from gustaw_audio_service.worker.engine import EngineProvider
from gustaw_audio_service.worker.parakeet_features import MEL_BANDS, Features, features, frame_count

# PARAKEET_WINDOW: the static input length of the encoder, in seconds. It is the chunk limit of the provider.
PARAKEET_WINDOW_S: float = 30.0
# PARAKEET_FRAME: the audio of one encoder frame, in seconds.
PARAKEET_FRAME_S: float = 0.08
# PARAKEET_MAX_SYMBOLS: the maximum number of tokens after each other with no advance of the frame.
PARAKEET_MAX_SYMBOLS: int = 10
# The static number of feature frames of the encoder input: PARAKEET_WINDOW_S of audio.
ENCODER_FRAMES: int = frame_count(int(PARAKEET_WINDOW_S * SAMPLE_RATE))
# The files of the model folder.
ENCODER_FILE: str = "encoder-model.onnx"
DECODER_JOINT_FILE: str = "decoder_joint-model.onnx"
VOCABULARY_FILE: str = "vocab.txt"
# The inputs and the outputs of the encoder.
ENCODER_FEATURES_INPUT: str = "audio_signal"
ENCODER_LENGTH_INPUT: str = "length"
ENCODER_OUTPUT: str = "outputs"
ENCODER_LENGTH_OUTPUT: str = "encoded_lengths"
# The inputs and the outputs of the decoder with the joint network.
JOINT_ENCODER_INPUT: str = "encoder_outputs"
JOINT_TARGETS_INPUT: str = "targets"
JOINT_TARGET_LENGTH_INPUT: str = "target_length"
JOINT_STATE_INPUTS: tuple[str, str] = ("input_states_1", "input_states_2")
JOINT_OUTPUT: str = "outputs"
JOINT_STATE_OUTPUTS: tuple[str, str] = ("output_states_1", "output_states_2")
# The size of the encoder output for one frame, and the shape of each state of the decoder.
ENCODER_SIZE: int = 1024
DECODER_STATE_SHAPE: tuple[int, int, int] = (2, 1, 640)
# The mark of a word start in a token.
WORD_START: str = "▁"
# A word with one of these ends closes a segment.
SENTENCE_ENDS: tuple[str, ...] = (".", "?", "!")
# The OpenVINO properties of the compile.
CACHE_DIR_PROPERTY: str = "CACHE_DIR"
PERFORMANCE_HINT_PROPERTY: str = "PERFORMANCE_HINT"
PERFORMANCE_HINT_VALUE: str = "LATENCY"
# The languages of Parakeet TDT 0.6b v3 (DESIGN, section 6.2.2).
PARAKEET_LANGUAGES: frozenset[str] = frozenset(
    "bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk".split()
)

type FloatArray = numpy.typing.NDArray[numpy.float32]
# The two states of the decoder.
type DecoderState = tuple[FloatArray, FloatArray]


@dataclass(frozen=True)
class Token:
    """One token of the greedy decode: its ID, its encoder frame and its duration in frames."""

    id: int
    frame: int
    duration: int


@dataclass(frozen=True)
class Encoded:
    """The encoder output [ENCODER_SIZE, frames] of a chunk and the number of its valid frames."""

    frames: FloatArray
    length: int


class ParakeetModelLike(Protocol):
    """The loaded encoder and decoder of the provider. A test can give a fake."""

    def encode(self, features: Features, length: int) -> Encoded:
        """Return the encoder output of the features [1, MEL_BANDS, ENCODER_FRAMES] with length valid frames."""
        ...

    def joint(self, frame: FloatArray, token: int, state: DecoderState) -> tuple[FloatArray, DecoderState]:
        """Return the logits (the tokens, the blank, the durations) and the new state for one frame [ENCODER_SIZE]."""
        ...


def greedy_decode[S](
    joint: Callable[[int, int, S], tuple[FloatArray, S]],
    state: S,
    frames: int,
    blank: int,
    max_symbols: int = PARAKEET_MAX_SYMBOLS,
) -> list[Token]:
    """Run the greedy decode of the TDT model over the encoder frames 0 to frames - 1.

    joint(frame, token, state) gives the logits and the new state. The logits are the tokens with
    the blank at the index blank, then one logit for each duration from 0 frames. The first token
    is the blank. A real token keeps its new state and becomes the next token. The frame advances
    by the duration. With the duration 0, it advances by one frame after a blank, or after
    max_symbols real tokens at the same frame.
    """
    tokens: list[Token] = []
    previous = blank
    frame = 0
    symbols = 0
    while frame < frames:
        logits, new_state = joint(frame, previous, state)
        if logits.size <= blank + 1:
            raise ValueError(f"the joint network gave {logits.size} logits: no duration after the blank {blank}")
        token = int(numpy.argmax(logits[: blank + 1]))
        duration = int(numpy.argmax(logits[blank + 1 :]))
        if token != blank:
            state = new_state
            previous = token
            tokens.append(Token(id=token, frame=frame, duration=duration))
            symbols += 1
        if duration > 0:
            frame += duration
            symbols = 0
        elif token == blank or symbols >= max_symbols:
            frame += 1
            symbols = 0
    return tokens


def read_vocabulary(path: Path) -> list[str]:
    """Read the vocabulary: one line "<token> <id>" for each token. The IDs are 0 to n - 1.

    The last ID is the blank. Raise ValueError for a line with no ID or a missing ID.
    """
    pieces: dict[int, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line:
            continue
        token, separator, identifier = line.rpartition(" ")
        if not separator or not identifier.isdigit():
            raise ValueError(f"{path}:{number}: expected '<token> <id>'")
        pieces[int(identifier)] = token
    if not pieces or sorted(pieces) != list(range(len(pieces))):
        raise ValueError(f"{path}: the IDs must be 0 to n - 1")
    return [pieces[index] for index in range(len(pieces))]


def _clamp(value: float, duration: float) -> float:
    return min(max(value, 0.0), duration)


def token_pieces(tokens: Sequence[Token], vocabulary: Sequence[str]) -> list[tuple[Token, str]]:
    """Return each token with its text from the vocabulary.

    This is the only function that changes a token ID to text. It removes each special token,
    e.g. <unk> or <|pl|>: a vocabulary entry that starts with "<" and ends with ">".
    """
    pieces = [(token, vocabulary[token.id]) for token in tokens]
    return [(token, piece) for token, piece in pieces if not is_special(piece)]


def is_special(piece: str) -> bool:
    """Return True for a special token of the vocabulary, e.g. <unk>, <|nospeech|> or <|pl|>."""
    return len(piece) >= 2 and piece.startswith("<") and piece.endswith(">")


def make_words(tokens: Sequence[Token], vocabulary: Sequence[str], duration: float) -> list[Word]:
    """Join the tokens into words. A token that starts with WORD_START starts a word.

    The start is the frame of the first token. The end is the frame of the last token plus its
    duration, at least one frame. Each time is limited to 0 to duration. The text has no
    WORD_START and no white space at its ends. A word with no text is removed.
    """
    groups: list[list[tuple[Token, str]]] = []
    for token, piece in token_pieces(tokens, vocabulary):
        if not groups or piece.startswith(WORD_START):
            groups.append([(token, piece)])
        else:
            groups[-1].append((token, piece))
    words: list[Word] = []
    for group in groups:
        text = "".join(piece for _, piece in group).replace(WORD_START, "").strip()
        if not text:
            continue
        start = group[0][0].frame * PARAKEET_FRAME_S
        last = group[-1][0]
        end = (last.frame + max(1, last.duration)) * PARAKEET_FRAME_S
        words.append(Word(start=_clamp(start, duration), end=_clamp(end, duration), word=text))
    return words


def make_segments(words: Sequence[Word]) -> list[Segment]:
    """Group the words into segments. A word that ends with one of SENTENCE_ENDS ends a segment.

    The last words make the last segment. The times are the start of the first word and the end
    of the last word. The text is the words, separated by one space.
    """
    segments: list[Segment] = []
    current: list[Word] = []
    for word in words:
        current.append(word)
        if word.word.endswith(SENTENCE_ENDS):
            segments.append(_segment(current))
            current = []
    if current:
        segments.append(_segment(current))
    return segments


def _segment(words: Sequence[Word]) -> Segment:
    return Segment(start=words[0].start, end=words[-1].end, text=" ".join(word.word for word in words))


def make_result(tokens: Sequence[Token], vocabulary: Sequence[str], duration: float, language: str | None) -> ChunkResult:
    """Make a chunk result from the tokens of the decode. The language is the request language."""
    words = make_words(tokens, vocabulary, duration)
    segments = make_segments(words)
    return ChunkResult(
        text=" ".join(segment.text for segment in segments),
        language=language,
        segments=tuple(segments),
        words=tuple(words),
    )


@runtime_checkable
class InferResultLike(Protocol):
    """The result of one inference: OVDict. The key is the name of an output port."""

    def __getitem__(self, key: str) -> object: ...


@runtime_checkable
class InferRequestLike(Protocol):
    """The function of InferRequest that the provider uses."""

    def infer(self, inputs: Mapping[str, numpy.typing.NDArray[numpy.float32 | numpy.int32 | numpy.int64]]) -> object: ...


@runtime_checkable
class CompiledModelLike(Protocol):
    """The function of CompiledModel that the provider uses."""

    def create_infer_request(self) -> object: ...


@runtime_checkable
class CoreLike(Protocol):
    """The functions of Core that the provider uses."""

    def read_model(self, model: str) -> object: ...

    def compile_model(self, model: object, device_name: str, config: dict[str, str]) -> object: ...


def _infer(request: InferRequestLike, inputs: Mapping[str, numpy.typing.NDArray[numpy.float32 | numpy.int32 | numpy.int64]]) -> InferResultLike:
    result = request.infer(inputs)
    if not isinstance(result, InferResultLike):
        raise RuntimeError("the result of the inference is not a mapping")
    return result


def compile_config(cache_dir: Path | None) -> dict[str, str]:
    """Return the compile configuration of each model. CACHE_DIR is in it only with a cache folder."""
    config = {PERFORMANCE_HINT_PROPERTY: PERFORMANCE_HINT_VALUE}
    if cache_dir is not None:
        config[CACHE_DIR_PROPERTY] = str(cache_dir)
    return config


class OpenVinoParakeetModel(ParakeetModelLike):
    """The encoder and the decoder with the joint network, compiled with OpenVINO on one backend.

    The stubs of openvino do not give the types of these functions. The protocols above give
    them, with a check at run time.
    """

    def __init__(self, model_dir: Path, backend: str, cache_dir: Path | None) -> None:
        # Import here: the main process does not need openvino. Block its telemetry first.
        block_openvino_telemetry()
        module = importlib.import_module("openvino")
        core: object = module.Core()
        if not isinstance(core, CoreLike):
            raise RuntimeError("openvino.Core does not have the expected functions")
        config = compile_config(cache_dir)
        # The NPU needs static shapes. The GPU gets the same shapes.
        encoder_shapes = {ENCODER_FEATURES_INPUT: [1, MEL_BANDS, ENCODER_FRAMES], ENCODER_LENGTH_INPUT: [1]}
        joint_shapes = {
            JOINT_ENCODER_INPUT: [1, ENCODER_SIZE, 1],
            JOINT_TARGETS_INPUT: [1, 1],
            JOINT_TARGET_LENGTH_INPUT: [1],
            JOINT_STATE_INPUTS[0]: list(DECODER_STATE_SHAPE),
            JOINT_STATE_INPUTS[1]: list(DECODER_STATE_SHAPE),
        }
        self._encoder = self._compile(core, model_dir / ENCODER_FILE, encoder_shapes, backend, config)
        self._joint = self._compile(core, model_dir / DECODER_JOINT_FILE, joint_shapes, backend, config)

    @staticmethod
    def _compile(
        core: CoreLike, path: Path, shapes: dict[str, list[int]], backend: str, config: dict[str, str]
    ) -> InferRequestLike:
        """Read the ONNX file, set the static shapes, compile it and return an infer request."""
        model = core.read_model(str(path))
        # openvino.Model forwards reshape with __getattr__. Thus isinstance with a protocol cannot find it.
        reshape = getattr(model, "reshape", None)
        if not callable(reshape):
            raise RuntimeError("openvino.Model does not have the function reshape")
        reshape(shapes)
        compiled = core.compile_model(model, backend, config)
        if not isinstance(compiled, CompiledModelLike):
            raise RuntimeError("openvino.CompiledModel does not have the expected functions")
        request = compiled.create_infer_request()
        if not isinstance(request, InferRequestLike):
            raise RuntimeError("openvino.InferRequest does not have the expected functions")
        return request

    def encode(self, features: Features, length: int) -> Encoded:
        result = _infer(
            self._encoder,
            {ENCODER_FEATURES_INPUT: features, ENCODER_LENGTH_INPUT: numpy.array([length], dtype=numpy.int64)},
        )
        frames = numpy.asarray(result[ENCODER_OUTPUT], dtype=numpy.float32)[0]
        valid = int(numpy.asarray(result[ENCODER_LENGTH_OUTPUT]).reshape(-1)[0])
        return Encoded(frames=frames, length=min(valid, frames.shape[1]))

    def joint(self, frame: FloatArray, token: int, state: DecoderState) -> tuple[FloatArray, DecoderState]:
        result = _infer(
            self._joint,
            {
                JOINT_ENCODER_INPUT: frame.reshape(1, ENCODER_SIZE, 1),
                JOINT_TARGETS_INPUT: numpy.array([[token]], dtype=numpy.int32),
                JOINT_TARGET_LENGTH_INPUT: numpy.array([1], dtype=numpy.int32),
                JOINT_STATE_INPUTS[0]: state[0],
                JOINT_STATE_INPUTS[1]: state[1],
            },
        )
        logits = numpy.asarray(result[JOINT_OUTPUT], dtype=numpy.float32).reshape(-1)
        new_state = (
            numpy.asarray(result[JOINT_STATE_OUTPUTS[0]], dtype=numpy.float32),
            numpy.asarray(result[JOINT_STATE_OUTPUTS[1]], dtype=numpy.float32),
        )
        return logits, new_state


def _initial_state() -> DecoderState:
    return (numpy.zeros(DECODER_STATE_SHAPE, dtype=numpy.float32), numpy.zeros(DECODER_STATE_SHAPE, dtype=numpy.float32))


class ParakeetProvider(EngineProvider):
    """Parakeet TDT with OpenVINO on the GPU or the NPU. It gives word times; it detects no language."""

    _CAPABILITIES = Capabilities(language_detection=False, prompt=False, word_times=True)

    def __init__(self, model: ParakeetModelLike | None = None, vocabulary: Sequence[str] | None = None) -> None:
        """model and vocabulary are a loaded model and its vocabulary, e.g. test doubles. Without them, load reads them."""
        self._model: ParakeetModelLike | None = model
        self._vocabulary: Sequence[str] | None = vocabulary

    @classmethod
    def backends(cls) -> frozenset[str]:
        return frozenset({GPU, NPU})

    @classmethod
    def chunk_limit_s(cls) -> float | None:
        return PARAKEET_WINDOW_S

    @property
    def capabilities(self) -> Capabilities:
        return self._CAPABILITIES

    def languages(self, model_dir: Path) -> frozenset[str] | None:
        return PARAKEET_LANGUAGES

    def load(self, model_dir: Path, backend: str, cache_dir: Path | None) -> None:
        self._vocabulary = read_vocabulary(model_dir / VOCABULARY_FILE)
        self._model = OpenVinoParakeetModel(model_dir, backend, cache_dir)

    def transcribe(self, audio: Audio, language: str | None, prompt: str | None) -> ChunkResult:
        model = self._model
        vocabulary = self._vocabulary
        if model is None or vocabulary is None:
            raise RuntimeError("the model is not loaded")
        length = frame_count(audio.size)
        if length > ENCODER_FRAMES:
            raise ValueError(
                f"the chunk of {audio_duration(audio):g} s is longer than the parakeet window of {PARAKEET_WINDOW_S:g} s"
            )
        chunk_features = features(audio)
        padded = numpy.zeros((1, MEL_BANDS, ENCODER_FRAMES), dtype=numpy.float32)
        padded[:, :, :length] = chunk_features
        encoded = model.encode(padded, length)
        encoder_frames = encoded.frames

        def joint(frame: int, token: int, state: DecoderState) -> tuple[FloatArray, DecoderState]:
            return model.joint(encoder_frames[:, frame], token, state)

        tokens = greedy_decode(joint, _initial_state(), encoded.length, blank=len(vocabulary) - 1)
        return make_result(tokens, vocabulary, audio_duration(audio), language)
