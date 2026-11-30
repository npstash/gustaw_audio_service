"""Tests of the selection of DESIGN, section 6.1.2, with a configuration set that has an NPU configuration."""

from collections.abc import Mapping

import pytest

from gustaw_audio_service.config import EngineConfig, SelectionConfig
from gustaw_audio_service.main.errors import InvalidValueError, ModelNotFoundError, ServiceError
from gustaw_audio_service.main.selection import RequestClass, parse_preferences, select

P = RequestClass.PERFORMANCE
N = RequestClass.NORMAL
B = RequestClass.BACKGROUND


def _item(config_id: str, engine: str, model: str, backend: str | None, quality: str, max_chunk_s: float) -> EngineConfig:
    return EngineConfig(config_id, engine, model, backend, quality, max_chunk_s)


# The default set of DESIGN, section 6.1.1, "Configurations".
CONFIGURATIONS: Mapping[str, EngineConfig] = {
    item.id: item
    for item in (
        _item("whisper-turbo-gpu", "whisper", "turbo", "GPU", "fast", 30),
        _item("whisper-large-v3-gpu", "whisper", "large-v3", "GPU", "accurate", 30),
        _item("parakeet-gpu", "parakeet", "tdt", "GPU", "fast", 32),
        _item("parakeet-npu", "parakeet", "tdt", "NPU", "fast", 32),
        _item("parakeet", "parakeet", "tdt", None, "fast", 32),
    )
}
WHISPER: SelectionConfig = SelectionConfig(default_engine="whisper", default_preferences=("performance",))
PARAKEET: SelectionConfig = SelectionConfig(default_engine="parakeet", default_preferences=("performance",))
TURBO: dict[str, str] = {"GPU": "whisper-turbo-gpu"}
LARGE: dict[str, str] = {"GPU": "whisper-large-v3-gpu"}
BOTH: dict[str, str] = {"GPU": "parakeet-gpu", "NPU": "parakeet-npu"}


@pytest.mark.parametrize(
    ("defaults", "model", "labels", "request_class", "workers", "max_chunk_s"),
    [
        # model auto: DEFAULT_PREFERENCES for no label; the first of quality and performance selects the model.
        (WHISPER, "auto", (), P, TURBO, 30),
        (WHISPER, "auto", ("quality",), N, LARGE, 30),
        (WHISPER, "auto", ("quality", "performance"), P, LARGE, 30),
        (WHISPER, "auto", ("performance", "quality"), P, TURBO, 30),
        (WHISPER, "auto", ("performance",), P, TURBO, 30),
        # The label performance at any place gives a performance request (ADL 20261115-11).
        # Whisper has no NPU configuration: background uses the GPU.
        (WHISPER, "auto", ("background",), B, TURBO, 30),
        (WHISPER, "auto", ("background", "quality"), B, LARGE, 30),
        (WHISPER, "auto", ("background", "performance"), P, TURBO, 30),
        (WHISPER, "auto", ("performance", "background"), P, TURBO, 30),
        # The engine parakeet has one quality: quality has no effect.
        (PARAKEET, "auto", (), P, BOTH, 32),
        (PARAKEET, "auto", ("quality",), N, {"GPU": "parakeet-gpu"}, 32),
        (PARAKEET, "auto", ("background",), B, {"NPU": "parakeet-npu"}, 32),
        # A configuration ID: only that configuration; the speed labels are allowed.
        (WHISPER, "whisper-large-v3-gpu", (), N, LARGE, 30),
        (WHISPER, "whisper-turbo-gpu", ("performance",), P, TURBO, 30),
        (WHISPER, "whisper-turbo-gpu", ("background",), B, TURBO, 30),
        # A configuration with no backend uses each backend that has the model, limited by the class.
        (WHISPER, "parakeet", ("performance",), P, BOTH, 32),
        (WHISPER, "parakeet", (), N, {"GPU": "parakeet-gpu"}, 32),
        (WHISPER, "parakeet", ("background",), B, {"NPU": "parakeet-npu"}, 32),
        # A configuration with a backend keeps its backend, also against the class.
        (WHISPER, "parakeet-gpu", ("background",), B, {"GPU": "parakeet-gpu"}, 32),
        (WHISPER, "parakeet-npu", (), N, {"NPU": "parakeet-npu"}, 32),
        (WHISPER, "parakeet-npu", ("performance",), P, {"NPU": "parakeet-npu"}, 32),
    ],
)
def test_selection_table(
    defaults: SelectionConfig,
    model: str,
    labels: tuple[str, ...],
    request_class: RequestClass,
    workers: dict[str, str],
    max_chunk_s: float,
) -> None:
    selection = select(CONFIGURATIONS, defaults, model, labels)
    assert selection.model_id == model
    assert selection.request_class is request_class
    assert dict(selection.workers) == workers
    assert list(selection.workers) == list(workers)
    assert selection.max_chunk_s == max_chunk_s
    first = CONFIGURATIONS[next(iter(workers.values()))]
    assert (selection.engine, selection.model) == (first.engine, first.model)


def test_selection_errors_have_the_codes_of_the_design() -> None:
    with pytest.raises(InvalidValueError) as quality:
        select(CONFIGURATIONS, WHISPER, "whisper-turbo-gpu", ("performance", "quality"))
    with pytest.raises(ModelNotFoundError) as unknown:
        select(CONFIGURATIONS, WHISPER, "whisper-tiny", ())
    with pytest.raises(InvalidValueError) as label:
        select(CONFIGURATIONS, WHISPER, "auto", ("fast",))
    with pytest.raises(InvalidValueError) as missing:
        select(CONFIGURATIONS, WHISPER, "", ())
    errors: list[ServiceError] = [quality.value, unknown.value, label.value, missing.value]
    assert [(error.status, error.error_type, error.code) for error in errors] == [
        (400, "invalid_request_error", "invalid_value"),
        (404, "invalid_request_error", "model_not_found"),
        (400, "invalid_request_error", "invalid_value"),
        (400, "invalid_request_error", "invalid_value"),
    ]
    assert [error.param for error in errors] == ["preferences", "model", "preferences", "model"]


def test_a_model_with_no_worker_is_not_found() -> None:
    configurations = {"parakeet": _item("parakeet", "parakeet", "tdt", None, "fast", 32)}
    with pytest.raises(ModelNotFoundError):
        select(configurations, PARAKEET, "parakeet", ())
    with pytest.raises(ModelNotFoundError):
        select(configurations, WHISPER, "auto", ())


def test_parse_preferences() -> None:
    assert parse_preferences(None) == ()
    assert parse_preferences("") == ()
    assert parse_preferences("  ") == ()
    assert parse_preferences("quality, performance") == ("quality", "performance")
    assert parse_preferences("background") == ("background",)
    for value in ("quality,,performance", "quality,", "Performance", "speed"):
        with pytest.raises(InvalidValueError):
            parse_preferences(value)
