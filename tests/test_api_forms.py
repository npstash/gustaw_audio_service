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
from gustaw_audio_service.config import CombinedConfig, ConfigItem, EngineConfig
from gustaw_audio_service.main.selection import Catalog
from gustaw_audio_service.shared import WorkerPoolStoppedError
from test_selection import MODELS, PARAKEET_CAPABILITIES, WHISPER_CAPABILITIES


def test_parse_fields_gives_the_defaults_and_normalizes_the_values() -> None:
    form = parse_fields({"model": " default ", "language": " PL ", "prompt": "  ", "preferences": " fast "}, b"x")
    assert form.upload == b"x"
    assert (form.form.model, form.form.language, form.form.prompt) == ("default", "pl", None)
    assert (form.form.priority, form.form.audio_preprocessing) == (True, True)
    assert (form.response_format, form.speakers) == (ResponseFormat.JSON, SpeakersMode.NONE)
    form = parse_fields(
        {"model": "m", "response_format": "verbose_json", "speakers": "identify", "language": "", "priority": " "}, b""
    )
    assert (form.response_format, form.speakers, form.form.language, form.form.priority) == (
        ResponseFormat.VERBOSE_JSON,
        SpeakersMode.IDENTIFY,
        None,
        True,
    )


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("false", False), (" false ", False), ("", True)])
def test_parse_fields_reads_priority(value: str, expected: bool) -> None:
    assert parse_fields({"model": "m", "priority": value}, b"x").form.priority is expected


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("false", False), ("  ", True)])
def test_parse_fields_reads_audio_preprocessing(value: str, expected: bool) -> None:
    form = parse_fields({"model": "m", "audio_preprocessing": value}, b"x").form
    assert form.audio_preprocessing is expected
    assert form.priority is True


@pytest.mark.parametrize(
    ("fields", "upload", "param"),
    [
        ({"model": "m"}, None, "file"),
        ({}, b"x", "model"),
        ({"model": "m", "response_format": "srt"}, b"x", "response_format"),
        ({"model": "m", "speakers": "everyone"}, b"x", "speakers"),
        ({"model": "m", "priority": "True"}, b"x", "priority"),
        ({"model": "m", "priority": "1"}, b"x", "priority"),
        ({"model": "m", "priority": "yes"}, b"x", "priority"),
        ({"model": "m", "audio_preprocessing": "False"}, b"x", "audio_preprocessing"),
        ({"model": "m", "audio_preprocessing": "0"}, b"x", "audio_preprocessing"),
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


def test_model_entries_of_the_configurations_and_of_the_aliases() -> None:
    configurations: dict[str, ConfigItem] = {
        item.id: item
        for item in (
            EngineConfig("whisper-turbo-gpu", "whisper", "turbo", "GPU"),
            CombinedConfig("combo", ("parakeet-npu", "whisper-turbo-gpu")),
            EngineConfig("parakeet-npu", "parakeet", "tdt", "NPU"),
        )
    }
    aliases = {"parakeet": "parakeet-npu", "default": "whisper-turbo-gpu"}
    pool = FakeWorkerPool({"whisper-turbo-gpu": WHISPER_CAPABILITIES, "parakeet-npu": PARAKEET_CAPABILITIES})
    models = model_entries(Catalog.build(configurations, MODELS, aliases, pool), 7)
    data = models["data"]
    assert isinstance(data, list)
    assert [entry["id"] for entry in data if isinstance(entry, dict)] == [
        "whisper-turbo-gpu",
        "combo",
        "parakeet-npu",
        "parakeet",
        "default",
    ]
    common = {"object": "model", "created": 7, "owned_by": "gustaw_audio_service"}
    assert data[0] == {
        "id": "whisper-turbo-gpu",
        **common,
        "engine": "whisper",
        "model_name": "turbo",
        "backend": "GPU",
        "traits": [],
        "max_chunk_s": 30,
        "capabilities": ["language_detection", "prompt", "word_times"],
    }
    assert data[1] == {"id": "combo", **common, "primary": "whisper-turbo-gpu", "guard": "parakeet-npu", "max_chunk_s": 20}
    assert data[2] == {
        "id": "parakeet-npu",
        **common,
        "engine": "parakeet",
        "model_name": "tdt",
        "backend": "NPU",
        "traits": ["no_hallucination"],
        "max_chunk_s": 20,
        "capabilities": ["word_times"],
    }
    assert data[3] == {"id": "parakeet", **common, "alias_of": "parakeet-npu"}
    assert data[4] == {"id": "default", **common, "alias_of": "whisper-turbo-gpu"}
