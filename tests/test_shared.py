"""Tests of the shared value types and of the messages on the pipe."""

import pickle

import numpy
import pytest

from gustaw_audio_service.shared import (
    SAMPLE_RATE,
    Capabilities,
    ChunkFailedError,
    ChunkResult,
    FailureReason,
    Segment,
    Word,
    audio_duration,
    check_audio,
)
from gustaw_audio_service.worker.messages import (
    ChunkDone,
    ChunkError,
    LoadFailed,
    MessageError,
    Ready,
    Shutdown,
    TranscribeRequest,
    describe_error,
    from_worker,
    to_worker,
)


def _result() -> ChunkResult:
    return ChunkResult(
        text="dzień dobry",
        language="pl",
        segments=(Segment(start=0.0, end=1.5, text="dzień dobry"),),
        words=(Word(start=0.0, end=0.6, word="dzień"), Word(start=0.7, end=1.5, word="dobry")),
    )


def test_capability_names_follow_the_design_order() -> None:
    assert Capabilities(language_detection=True, prompt=True, word_times=True).names() == (
        "language_detection",
        "prompt",
        "word_times",
    )
    assert Capabilities(language_detection=False, prompt=False, word_times=True).names() == ("word_times",)


def test_check_audio_accepts_only_float32_mono_with_samples() -> None:
    check_audio(numpy.zeros(10, dtype=numpy.float32))
    for bad in (
        numpy.zeros(10, dtype=numpy.float64),
        numpy.zeros((2, 10), dtype=numpy.float32),
        numpy.zeros(0, dtype=numpy.float32),
    ):
        with pytest.raises(ValueError):
            check_audio(bad)
    assert audio_duration(numpy.zeros(SAMPLE_RATE * 2, dtype=numpy.float32)) == 2.0


def test_chunk_failed_error_has_its_fields() -> None:
    error = ChunkFailedError("whisper-turbo-gpu", FailureReason.TIMEOUT, "no result", 2)
    assert (error.configuration_id, error.reason, error.detail, error.attempts) == (
        "whisper-turbo-gpu",
        FailureReason.TIMEOUT,
        "no result",
        2,
    )
    assert "timeout" in str(error)


def test_messages_survive_pickle() -> None:
    audio = numpy.arange(16, dtype=numpy.float32)
    request = TranscribeRequest(chunk_id=7, audio=audio, language="pl", prompt="Gustaw")
    copy = to_worker(pickle.loads(pickle.dumps(request)))
    assert isinstance(copy, TranscribeRequest)
    assert (copy.chunk_id, copy.language, copy.prompt) == (7, "pl", "Gustaw")
    assert copy.audio.dtype == numpy.float32
    assert numpy.array_equal(copy.audio, audio)
    assert isinstance(to_worker(pickle.loads(pickle.dumps(Shutdown()))), Shutdown)
    for message in (Ready(), LoadFailed(error="x"), ChunkDone(chunk_id=1, result=_result()), ChunkError(chunk_id=1, error="y")):
        assert from_worker(pickle.loads(pickle.dumps(message))) == message


def test_a_message_of_the_wrong_direction_raises_message_error() -> None:
    with pytest.raises(MessageError):
        to_worker(Ready())
    with pytest.raises(MessageError):
        from_worker(Shutdown())
    with pytest.raises(MessageError):
        from_worker("text")


def test_describe_error_names_the_type() -> None:
    assert describe_error(RuntimeError("bad")) == "RuntimeError: bad"
    assert describe_error(MemoryError()) == "MemoryError"
