"""Unit tests of the form check and of the JSON bodies of the api (DESIGN, section 6.1.1)."""

import pytest

from gustaw_audio_service.main.errors import (
    InternalServerError,
    InvalidValueError,
    ModelNotFoundError,
    RequestListFullError,
)
from gustaw_audio_service.main.forms import FORM_OVERHEAD_BYTES, body_limit_bytes, parse_fields, upload_limit_bytes
from gustaw_audio_service.main.merger import MergeWarning, Transcript, TranscriptSegment
from gustaw_audio_service.main.responses import (
    ResponseFormat,
    SpeakersMode,
    error_body,
    format_result,
    model_entries,
    service_error,
)
from fake_worker_pool import FakeWorkerPool
from gustaw_audio_service.config import EngineConfig
from gustaw_audio_service.main.selection import Catalog
from gustaw_audio_service.shared import WorkerPoolStoppedError
from test_selection import MODELS, PARAKEET_CAPABILITIES, WHISPER_CAPABILITIES


def test_parse_fields_gives_the_defaults_and_normalizes_the_values() -> None:
    form = parse_fields({"model": " auto ", "language": " PL ", "prompt": "  ", "preferences": " fast "}, b"x")
    assert form.upload == b"x"
    assert (form.form.model, form.form.language, form.form.prompt, form.form.preferences) == (
        "auto",
        "pl",
        None,
        " fast ",
    )
    assert (form.response_format, form.speakers) == (ResponseFormat.JSON, SpeakersMode.NONE)
    form = parse_fields({"model": "m", "response_format": "verbose_json", "speakers": "identify", "language": ""}, b"")
    assert (form.response_format, form.speakers, form.form.language) == (
        ResponseFormat.VERBOSE_JSON,
        SpeakersMode.IDENTIFY,
        None,
    )


@pytest.mark.parametrize(
    ("fields", "upload", "param"),
    [
        ({"model": "m"}, None, "file"),
        ({}, b"x", "model"),
        ({"model": "m", "response_format": "srt"}, b"x", "response_format"),
        ({"model": "m", "speakers": "everyone"}, b"x", "speakers"),
    ],
)
def test_parse_fields_rejects_a_missing_or_bad_field(fields: dict[str, str], upload: bytes | None, param: str) -> None:
    with pytest.raises(InvalidValueError) as error:
        parse_fields(fields, upload)
    assert (error.value.status, error.value.code, error.value.param) == (400, "invalid_value", param)


def test_the_limits_are_in_binary_megabytes() -> None:
    assert upload_limit_bytes(30) == 30 * 1024 * 1024
    assert body_limit_bytes(1) == 1024 * 1024 + FORM_OVERHEAD_BYTES


TRANSCRIPT: Transcript = Transcript(
    text="a b",
    language="pl",
    duration_s=12.34567,
    segments=(
        TranscriptSegment(0.0, 1.23449, "a", "pl"),
        TranscriptSegment(1.23449, 12.34567, "b", None),
    ),
    words=None,
    warnings=(MergeWarning("overlap_text_kept", "kept"),),
)


def test_format_result_json_has_only_the_text() -> None:
    assert format_result(TRANSCRIPT, ("x",), ResponseFormat.JSON) == {"text": "a b"}


def test_format_result_verbose_json_has_each_field_with_times_in_milliseconds() -> None:
    assert format_result(TRANSCRIPT, ("x", "y"), ResponseFormat.VERBOSE_JSON) == {
        "text": "a b",
        "language": "pl",
        "duration": 12.346,
        "segments": [
            {"start": 0.0, "end": 1.234, "text": "a", "language": "pl"},
            {"start": 1.234, "end": 12.346, "text": "b", "language": None},
        ],
        "model": ["x", "y"],
        "warnings": [{"code": "overlap_text_kept", "message": "kept"}],
    }


def test_error_body_and_service_error() -> None:
    assert error_body(ModelNotFoundError("m")) == {
        "error": {
            "message": "the model 'm' does not exist",
            "type": "invalid_request_error",
            "code": "model_not_found",
            "param": "model",
        }
    }
    full = RequestListFullError(5)
    assert service_error(full) is full
    internal = service_error(WorkerPoolStoppedError())
    assert isinstance(internal, InternalServerError)
    assert (internal.status, internal.error_type, internal.code, internal.param) == (500, "server_error", "internal_error", None)


def test_model_entries_of_workers_and_of_configurations_with_open_parts() -> None:
    configurations = {
        item.id: item
        for item in (
            EngineConfig("whisper-turbo-gpu", "whisper", "turbo", "GPU"),
            EngineConfig("parakeet-npu", "parakeet", "tdt", "NPU"),
            EngineConfig("parakeet", "parakeet", "tdt", None),
            EngineConfig("npu", None, None, "NPU"),
            EngineConfig("whisper-large", "whisper", "large-v3", None),
        )
    }
    pool = FakeWorkerPool({"whisper-turbo-gpu": WHISPER_CAPABILITIES, "parakeet-npu": PARAKEET_CAPABILITIES})
    models = model_entries(Catalog.build(configurations, MODELS, "parakeet", pool), 7)
    data = models["data"]
    assert isinstance(data, list)
    # A configuration with open parts and no candidate has no entry.
    assert [entry["id"] for entry in data if isinstance(entry, dict)] == [
        "whisper-turbo-gpu",
        "parakeet-npu",
        "parakeet",
        "npu",
        "auto",
        "default",
    ]
    common = {"object": "model", "created": 7, "owned_by": "gustaw_audio_service"}
    assert data[1] == {
        "id": "parakeet-npu",
        **common,
        "engine": "parakeet",
        "model_name": "tdt",
        "backend": "NPU",
        "traits": ["fast", "no_hallucination"],
        "max_chunk_s": 20,
        "capabilities": ["word_times"],
    }
    assert data[2] == {"id": "parakeet", **common, "engine": "parakeet", "model_name": "tdt", "candidates": ["parakeet-npu"]}
    assert data[3] == {"id": "npu", **common, "backend": "NPU", "candidates": ["parakeet-npu"]}
    assert data[4] == {"id": "auto", **common, "candidates": ["whisper-turbo-gpu", "parakeet-npu"]}
    # default has the fixed parts and the candidates of DEFAULT_CONFIG.
    assert data[5] == {"id": "default", **common, "engine": "parakeet", "model_name": "tdt", "candidates": ["parakeet-npu"]}
