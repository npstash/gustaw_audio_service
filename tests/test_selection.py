"""Tests of the selection of DESIGN, section 6.1.2, with the default set of workers and configurations.

The other tests of the service import the configuration set and the worker values of this module.
"""

from collections.abc import Mapping

import pytest

from fake_worker_pool import FakeWorkerPool
from gustaw_audio_service.config import EngineConfig, ModelSource
from gustaw_audio_service.main.errors import InvalidValueError, ModelNotFoundError, ServiceError
from gustaw_audio_service.main.selection import Catalog, RequestClass, parse_preferences, select
from gustaw_audio_service.shared import Capabilities

P = RequestClass.PRIORITY
N = RequestClass.NORMAL
B = RequestClass.BACKGROUND

TURBO: str = "whisper-turbo-gpu"
LARGE: str = "whisper-large-v3-gpu"
PARAKEET_GPU: str = "parakeet-gpu"
PARAKEET_NPU: str = "parakeet-npu"
WORKERS: tuple[str, ...] = (TURBO, LARGE, PARAKEET_GPU, PARAKEET_NPU)
# The maximum chunk length of the Parakeet model of the tests. It differs from Whisper.
PARAKEET_MAX_CHUNK_S: float = 20.0


def _item(config_id: str, engine: str | None, model: str | None = None, backend: str | None = None) -> EngineConfig:
    return EngineConfig(config_id, engine, model, backend)


def _model(name: str, traits: tuple[str, ...], max_chunk_s: float) -> ModelSource:
    return ModelSource(name, "repo/" + name, "0" * 40, None, traits, max_chunk_s)


# The default set of DESIGN, section 6.1.1, "Configurations", in the order of the file.
CONFIGURATIONS: Mapping[str, EngineConfig] = {
    item.id: item
    for item in (
        _item(TURBO, "whisper", "turbo", "GPU"),
        _item(LARGE, "whisper", "large-v3", "GPU"),
        _item(PARAKEET_GPU, "parakeet", "tdt", "GPU"),
        _item(PARAKEET_NPU, "parakeet", "tdt", "NPU"),
        _item("whisper", "whisper"),
        _item("parakeet", "parakeet", "tdt"),
    )
}
MODELS: Mapping[str, ModelSource] = {
    item.name: item
    for item in (
        _model("turbo", ("fast",), 30),
        _model("large-v3", ("accurate",), 30),
        _model("tdt", ("fast", "no_hallucination"), PARAKEET_MAX_CHUNK_S),
        ModelSource("silero-vad", "repo/silero-vad", "0" * 40, None),
    )
}
DEFAULT_CONFIG: str = "whisper"
WHISPER_CAPABILITIES: Capabilities = Capabilities(language_detection=True, prompt=True, word_times=True)
PARAKEET_CAPABILITIES: Capabilities = Capabilities(language_detection=False, prompt=False, word_times=True)
# Whisper knows ja; Parakeet does not.
WHISPER_LANGUAGES: frozenset[str] = frozenset({"en", "pl", "ja"})
PARAKEET_LANGUAGES: frozenset[str] = frozenset({"en", "pl", "de"})
WORKER_CAPABILITIES: Mapping[str, Capabilities] = {
    TURBO: WHISPER_CAPABILITIES,
    LARGE: WHISPER_CAPABILITIES,
    PARAKEET_GPU: PARAKEET_CAPABILITIES,
    PARAKEET_NPU: PARAKEET_CAPABILITIES,
}
WORKER_LANGUAGES: Mapping[str, frozenset[str] | None] = {
    TURBO: WHISPER_LANGUAGES,
    LARGE: WHISPER_LANGUAGES,
    PARAKEET_GPU: PARAKEET_LANGUAGES,
    PARAKEET_NPU: PARAKEET_LANGUAGES,
}


def fake_pool(auto_complete: bool = False) -> FakeWorkerPool:
    """Return a fake worker pool with each worker of CONFIGURATIONS."""
    return FakeWorkerPool(WORKER_CAPABILITIES, auto_complete=auto_complete, languages=WORKER_LANGUAGES)


def catalog(pool: FakeWorkerPool | None = None) -> Catalog:
    return Catalog.build(CONFIGURATIONS, MODELS, DEFAULT_CONFIG, pool or fake_pool())


@pytest.mark.parametrize(
    ("model", "preferences", "language", "prompt", "worker", "request_class"),
    [
        # auto: each worker is a candidate.
        ("auto", "", None, None, TURBO, N),
        ("auto", "fast", None, None, TURBO, N),
        ("auto", "accurate", None, None, LARGE, N),
        ("auto", "priority", None, None, TURBO, P),
        ("auto", "priority, accurate", None, None, LARGE, P),
        ("auto", "background", None, None, PARAKEET_NPU, B),
        ("auto", "background, fast", None, None, PARAKEET_NPU, B),
        # accurate has no candidate on the NPU: the filter is skipped.
        ("auto", "background, accurate", None, None, PARAKEET_NPU, B),
        # background keeps the slowest backend of the list: the GPU.
        ("auto", "accurate, background", None, None, LARGE, B),
        ("auto", "no_hallucination", None, None, PARAKEET_GPU, N),
        # The language filter comes first: Parakeet does not know ja.
        ("auto", "background", "ja", None, TURBO, B),
        ("auto", "no_hallucination", "ja", None, TURBO, N),
        # No candidate of no_hallucination has the capability prompt: the prompt filter is skipped.
        ("auto", "no_hallucination", None, "Gustaw", PARAKEET_GPU, N),
        ("auto", "language_detection, background", None, None, TURBO, B),
        # The first of priority and background gives the class.
        ("auto", "priority, background", None, None, TURBO, P),
        ("auto", "background, priority", None, None, PARAKEET_NPU, B),
        # default is DEFAULT_CONFIG: the engine whisper.
        ("default", "", None, None, TURBO, N),
        ("default", "accurate", None, None, LARGE, N),
        ("default", "background", None, None, TURBO, B),
        # A configuration with an open backend.
        ("parakeet", "", None, None, PARAKEET_GPU, N),
        ("parakeet", "background", None, None, PARAKEET_NPU, B),
        ("parakeet", "priority", None, None, PARAKEET_GPU, P),
        # A worker configuration: its only candidate stays; a label with no candidate is skipped.
        (PARAKEET_GPU, "accurate", None, None, PARAKEET_GPU, N),
        (PARAKEET_NPU, "priority", None, None, PARAKEET_NPU, P),
        (LARGE, "fast", None, None, LARGE, N),
        # The prompt filter keeps the candidates with the capability prompt.
        ("auto", "fast", None, "Gustaw", TURBO, N),
        ("auto", "fast, background", None, "Gustaw", PARAKEET_NPU, B),
    ],
)
def test_selection_table(
    model: str,
    preferences: str,
    language: str | None,
    prompt: str | None,
    worker: str,
    request_class: RequestClass,
) -> None:
    table = catalog()
    selection = select(table, model, parse_preferences(preferences, table.labels), language, prompt)
    assert selection.model_id == model
    assert selection.configuration_id == worker
    assert selection.request_class is request_class
    item = CONFIGURATIONS[worker]
    assert (selection.worker.engine, selection.worker.model, selection.backend) == (item.engine, item.model, item.backend)
    expected_chunk_s = PARAKEET_MAX_CHUNK_S if item.engine == "parakeet" else 30
    assert selection.max_chunk_s == expected_chunk_s


def test_candidates_match_the_fixed_parts_in_the_order_of_the_file() -> None:
    table = catalog()
    assert [worker.configuration_id for worker in table.candidates("auto")] == list(WORKERS)
    assert [worker.configuration_id for worker in table.candidates("default")] == [TURBO, LARGE]
    assert [worker.configuration_id for worker in table.candidates("whisper")] == [TURBO, LARGE]
    assert [worker.configuration_id for worker in table.candidates("parakeet")] == [PARAKEET_GPU, PARAKEET_NPU]
    assert [worker.configuration_id for worker in table.candidates(PARAKEET_NPU)] == [PARAKEET_NPU]
    assert table.labels == {"priority", "background", "language_detection", "fast", "accurate", "no_hallucination"}


def test_the_tie_prefers_capabilities_then_the_backend_then_the_file_order() -> None:
    configurations = {
        "a-npu": _item("a-npu", "parakeet", "tdt", "NPU"),
        "b-gpu": _item("b-gpu", "parakeet", "tdt", "GPU"),
        "c-gpu": _item("c-gpu", "parakeet", "tdt", "GPU"),
    }
    few = Capabilities(language_detection=False, prompt=False, word_times=True)
    more = Capabilities(language_detection=True, prompt=False, word_times=True)
    # The NPU worker has the most capabilities: it wins against a faster backend.
    pool = FakeWorkerPool({"a-npu": more, "b-gpu": few, "c-gpu": few})
    assert select(Catalog.build(configurations, MODELS, "a-npu", pool), "auto", ()).configuration_id == "a-npu"
    # With the same capabilities, the GPU wins; between two GPU workers, the first one of the file wins.
    pool = FakeWorkerPool({"a-npu": few, "b-gpu": few, "c-gpu": few})
    assert select(Catalog.build(configurations, MODELS, "a-npu", pool), "auto", ()).configuration_id == "b-gpu"


def test_selection_errors_have_the_codes_of_the_design() -> None:
    table = catalog()
    with pytest.raises(ModelNotFoundError) as unknown:
        select(table, "whisper-tiny", ())
    with pytest.raises(InvalidValueError) as label:
        select(table, "auto", ("speed",))
    with pytest.raises(InvalidValueError) as missing:
        select(table, "", ())
    with pytest.raises(InvalidValueError) as language:
        select(table, "auto", (), "xx")
    with pytest.raises(InvalidValueError) as parakeet_language:
        select(table, "parakeet", ("background",), "ja")
    errors: list[ServiceError] = [unknown.value, label.value, missing.value, language.value, parakeet_language.value]
    assert [(error.status, error.error_type, error.code) for error in errors] == [
        (404, "invalid_request_error", "model_not_found"),
        (400, "invalid_request_error", "invalid_value"),
        (400, "invalid_request_error", "invalid_value"),
        (400, "invalid_request_error", "invalid_value"),
        (400, "invalid_request_error", "invalid_value"),
    ]
    assert [error.param for error in errors] == ["model", "preferences", "model", "language", "language"]


@pytest.mark.parametrize("label", ["performance", "quality"])
def test_the_old_labels_are_unknown(label: str) -> None:
    table = catalog()
    with pytest.raises(InvalidValueError) as error:
        select(table, "auto", (label,))
    assert error.value.param == "preferences"
    with pytest.raises(InvalidValueError):
        parse_preferences(label, table.labels)


def test_a_configuration_with_no_candidate_is_not_found() -> None:
    configurations = {
        PARAKEET_NPU: _item(PARAKEET_NPU, "parakeet", "tdt", "NPU"),
        "whisper": _item("whisper", "whisper"),
    }
    table = Catalog.build(configurations, MODELS, PARAKEET_NPU, FakeWorkerPool({PARAKEET_NPU: PARAKEET_CAPABILITIES}))
    with pytest.raises(ModelNotFoundError):
        select(table, "whisper", ())
    with pytest.raises(ModelNotFoundError):
        table.check_model("whisper")


def test_build_rejects_auto_or_default_with_no_candidate() -> None:
    whisper = _item("whisper", "whisper")
    # default (whisper) has no candidate.
    configurations = {PARAKEET_NPU: _item(PARAKEET_NPU, "parakeet", "tdt", "NPU"), "whisper": whisper}
    with pytest.raises(ValueError, match="'default' has no candidate"):
        Catalog.build(configurations, MODELS, "whisper", FakeWorkerPool({PARAKEET_NPU: PARAKEET_CAPABILITIES}))
    # No worker configuration: auto has no candidate.
    with pytest.raises(ValueError, match="'auto' has no candidate"):
        Catalog.build({"whisper": whisper}, MODELS, "whisper", FakeWorkerPool({}))


def test_the_errors_of_model_come_before_the_errors_of_the_labels() -> None:
    table = catalog()
    with pytest.raises(ModelNotFoundError):
        select(table, "whisper-tiny", ("speed",))
    with pytest.raises(InvalidValueError) as empty:
        select(table, "", ("speed",))
    assert empty.value.param == "model"
    with pytest.raises(InvalidValueError) as label:
        select(table, "auto", ("speed",), "xx")
    assert label.value.param == "preferences"


def test_build_rejects_a_worker_configuration_with_no_worker() -> None:
    with pytest.raises(ValueError):
        Catalog.build(CONFIGURATIONS, MODELS, DEFAULT_CONFIG, FakeWorkerPool({TURBO: WHISPER_CAPABILITIES}))


def test_parse_preferences() -> None:
    known = catalog().labels
    assert parse_preferences(None, known) == ()
    assert parse_preferences("", known) == ()
    assert parse_preferences("  ", known) == ()
    assert parse_preferences("accurate, priority", known) == ("accurate", "priority")
    assert parse_preferences("background", known) == ("background",)
    for value in ("fast,,priority", "fast,", "Priority", "speed"):
        with pytest.raises(InvalidValueError):
            parse_preferences(value, known)
