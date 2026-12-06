"""Tests of the selection of DESIGN, section 6.1.2, with the default set of configurations and aliases.

The other tests of the service import the configuration set and the worker values of this module.
"""

from collections.abc import Mapping

import pytest

from fake_worker_pool import FakeWorkerPool
from gustaw_audio_service.config import CombinedConfig, ConfigItem, EngineConfig, ModelSource
from gustaw_audio_service.main.errors import InvalidValueError, ModelNotFoundError, ServiceError
from gustaw_audio_service.main.selection import Catalog, RequestClass, select
from gustaw_audio_service.shared import Capabilities

P = RequestClass.PRIORITY
N = RequestClass.NORMAL

TURBO: str = "whisper-turbo-gpu"
LARGE: str = "whisper-large-v3-gpu"
PARAKEET_GPU: str = "parakeet-gpu"
PARAKEET_NPU: str = "parakeet-npu"
COMBO: str = "whisper-turbo-parakeet-combo"
WORKERS: tuple[str, ...] = (TURBO, LARGE, PARAKEET_GPU, PARAKEET_NPU)
# The maximum chunk length of the Parakeet model of the tests. It differs from Whisper.
PARAKEET_MAX_CHUNK_S: float = 20.0


def _item(config_id: str, engine: str, model: str, backend: str) -> EngineConfig:
    return EngineConfig(config_id, engine, model, backend)


def _model(name: str, traits: tuple[str, ...], max_chunk_s: float) -> ModelSource:
    return ModelSource(name, "repo/" + name, "0" * 40, None, traits, max_chunk_s)


# The default set of DESIGN, section 6.1.1, "Configurations", in the order of the file.
CONFIGURATIONS: Mapping[str, ConfigItem] = {
    item.id: item
    for item in (
        _item(TURBO, "whisper", "turbo", "GPU"),
        _item(LARGE, "whisper", "large-v3", "GPU"),
        _item(PARAKEET_GPU, "parakeet", "tdt", "GPU"),
        _item(PARAKEET_NPU, "parakeet", "tdt", "NPU"),
        CombinedConfig(COMBO, (TURBO, PARAKEET_NPU)),
    )
}
# The default aliases of DESIGN, section 6.1.1, in the order of the file.
ALIASES: Mapping[str, str] = {"whisper": TURBO, "parakeet": PARAKEET_GPU, "default": TURBO}
MODELS: Mapping[str, ModelSource] = {
    item.name: item
    for item in (
        _model("turbo", (), 30),
        _model("large-v3", (), 30),
        _model("tdt", ("no_hallucination",), PARAKEET_MAX_CHUNK_S),
        ModelSource("silero-vad", "repo/silero-vad", "0" * 40, None),
    )
}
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
    return Catalog.build(CONFIGURATIONS, MODELS, ALIASES, pool or fake_pool())


@pytest.mark.parametrize(
    ("model", "language", "workers", "max_chunk_s"),
    [
        (TURBO, None, (TURBO,), 30),
        (LARGE, "ja", (LARGE,), 30),
        (PARAKEET_GPU, None, (PARAKEET_GPU,), PARAKEET_MAX_CHUNK_S),
        (PARAKEET_NPU, "pl", (PARAKEET_NPU,), PARAKEET_MAX_CHUNK_S),
        # An alias gives its configuration.
        ("whisper", None, (TURBO,), 30),
        ("parakeet", "de", (PARAKEET_GPU,), PARAKEET_MAX_CHUNK_S),
        ("default", "ja", (TURBO,), 30),
    ],
)
def test_selection_of_configurations_and_aliases(
    model: str, language: str | None, workers: tuple[str, ...], max_chunk_s: float
) -> None:
    selection = select(catalog(), model, language)
    assert selection.model_id == model
    assert selection.configuration_id == workers[0]
    assert tuple(worker.configuration_id for worker in selection.workers) == workers
    assert selection.guard is None
    assert selection.request_class is P
    item = CONFIGURATIONS[workers[0]]
    assert isinstance(item, EngineConfig)
    worker = selection.primary
    assert (worker.engine, worker.model, worker.backend) == (item.engine, item.model, item.backend)
    assert selection.backends == (item.backend,)
    assert selection.max_chunk_s == max_chunk_s


def test_the_field_priority_gives_the_class() -> None:
    table = catalog()
    assert select(table, TURBO).request_class is P
    assert select(table, TURBO, priority=True).request_class is P
    assert select(table, TURBO, priority=False).request_class is N


def test_the_traits_are_properties_of_the_workers() -> None:
    table = catalog()
    assert [table.configurations[item].primary.no_hallucination for item in WORKERS] == [False, False, True, True]
    assert [table.configurations[item].guard for item in WORKERS] == [None] * 4
    assert table.configurations[PARAKEET_NPU].primary.traits == ("no_hallucination",)
    assert table.configurations[TURBO].primary.traits == ()


def test_the_combined_configuration_has_a_primary_and_a_guard() -> None:
    table = catalog()
    selection = select(table, COMBO, "pl", priority=False)
    assert (selection.model_id, selection.configuration_id, selection.request_class) == (COMBO, COMBO, N)
    assert selection.primary.configuration_id == TURBO
    assert selection.guard is not None and selection.guard.configuration_id == PARAKEET_NPU
    assert selection.backends == ("GPU", "NPU")
    # The maximum chunk length is the smaller value of the two models.
    assert selection.max_chunk_s == PARAKEET_MAX_CHUNK_S
    assert table.configurations[COMBO].max_chunk_s == PARAKEET_MAX_CHUNK_S
    # Each worker must know the language: Parakeet does not know ja.
    with pytest.raises(InvalidValueError) as error:
        select(table, COMBO, "ja")
    assert error.value.param == "language"


def test_the_guard_is_the_worker_with_the_trait_no_hallucination_in_each_order() -> None:
    configurations = {**CONFIGURATIONS, COMBO: CombinedConfig(COMBO, (PARAKEET_GPU, LARGE))}
    item = Catalog.build(configurations, MODELS, ALIASES, fake_pool()).configurations[COMBO]
    assert item.primary.configuration_id == LARGE
    assert item.guard is not None and item.guard.configuration_id == PARAKEET_GPU
    assert [worker.configuration_id for worker in item.workers] == [LARGE, PARAKEET_GPU]


@pytest.mark.parametrize(
    "combine",
    [(TURBO, LARGE), (PARAKEET_GPU, PARAKEET_NPU), (TURBO, "whisper-tiny")],
    ids=["no guard", "two guards", "unknown worker"],
)
def test_build_rejects_a_combined_configuration_without_one_guard_and_one_primary(combine: tuple[str, str]) -> None:
    configurations = {**CONFIGURATIONS, COMBO: CombinedConfig(COMBO, combine)}
    with pytest.raises(ValueError, match=COMBO):
        Catalog.build(configurations, MODELS, ALIASES, fake_pool())


def test_selection_errors_have_the_codes_of_the_design() -> None:
    table = catalog()
    with pytest.raises(ModelNotFoundError) as unknown:
        select(table, "whisper-tiny")
    with pytest.raises(InvalidValueError) as missing:
        select(table, "")
    with pytest.raises(InvalidValueError) as language:
        select(table, TURBO, "xx")
    with pytest.raises(InvalidValueError) as parakeet_language:
        select(table, "parakeet", "ja")
    errors: list[ServiceError] = [unknown.value, missing.value, language.value, parakeet_language.value]
    assert [(error.status, error.error_type, error.code) for error in errors] == [
        (404, "invalid_request_error", "model_not_found"),
        (400, "invalid_request_error", "invalid_value"),
        (400, "invalid_request_error", "invalid_value"),
        (400, "invalid_request_error", "invalid_value"),
    ]
    assert [error.param for error in errors] == ["model", "model", "language", "language"]


@pytest.mark.parametrize("model", ["auto", "Default", "whisper-turbo"])
def test_removed_and_unknown_values_of_model_are_not_found(model: str) -> None:
    with pytest.raises(ModelNotFoundError):
        select(catalog(), model)


def test_the_errors_of_model_come_before_the_errors_of_the_language() -> None:
    table = catalog()
    with pytest.raises(ModelNotFoundError):
        select(table, "whisper-tiny", "xx")
    with pytest.raises(InvalidValueError) as empty:
        select(table, "", "xx")
    assert empty.value.param == "model"


def test_build_rejects_a_worker_configuration_with_no_worker() -> None:
    with pytest.raises(ValueError):
        Catalog.build(CONFIGURATIONS, MODELS, ALIASES, FakeWorkerPool({TURBO: WHISPER_CAPABILITIES}))


def test_build_rejects_an_alias_of_an_unknown_configuration_and_a_model_with_no_max_chunk_s() -> None:
    with pytest.raises(ValueError, match="alias"):
        Catalog.build(CONFIGURATIONS, MODELS, {**ALIASES, "large": "whisper-large"}, fake_pool())
    models = {**MODELS, "turbo": ModelSource("turbo", "repo/turbo", "0" * 40, None)}
    with pytest.raises(ValueError, match="max_chunk_s"):
        Catalog.build(CONFIGURATIONS, models, ALIASES, fake_pool())
