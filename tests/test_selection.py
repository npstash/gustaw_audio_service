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

A_GPU: str = "a-gpu"
A2_GPU: str = "a2-gpu"
B_GPU: str = "b-gpu"
B_NPU: str = "b-npu"
COMBO: str = "combo"
WORKERS: tuple[str, ...] = (A_GPU, A2_GPU, B_GPU, B_NPU)
# The maximum chunk length of the model of engine-b. It differs from the models of engine-a.
B_MAX_CHUNK_S: float = 20.0


def _item(config_id: str, engine: str, model: str, backend: str) -> EngineConfig:
    return EngineConfig(config_id, engine, model, backend)


def _model(name: str, traits: tuple[str, ...], max_chunk_s: float) -> ModelSource:
    return ModelSource(name, "repo/" + name, "0" * 40, None, traits, max_chunk_s)


# The default set of DESIGN, section 6.1.1, "Configurations", in the order of the file.
CONFIGURATIONS: Mapping[str, ConfigItem] = {
    item.id: item
    for item in (
        _item(A_GPU, "engine-a", "model-a", "GPU"),
        _item(A2_GPU, "engine-a", "model-a2", "GPU"),
        _item(B_GPU, "engine-b", "model-b", "GPU"),
        _item(B_NPU, "engine-b", "model-b", "NPU"),
        CombinedConfig(COMBO, (A_GPU, B_NPU)),
    )
}
# The default aliases of DESIGN, section 6.1.1, in the order of the file.
ALIASES: Mapping[str, str] = {"a": A_GPU, "b": B_GPU, "default": A_GPU}
MODELS: Mapping[str, ModelSource] = {
    item.name: item
    for item in (
        _model("model-a", (), 30),
        _model("model-a2", (), 30),
        _model("model-b", ("no_hallucination",), B_MAX_CHUNK_S),
        ModelSource("vad-model", "repo/vad-model", "0" * 40, None),
    )
}
A_CAPABILITIES: Capabilities = Capabilities(language_detection=True, prompt=True, word_times=True)
B_CAPABILITIES: Capabilities = Capabilities(language_detection=False, prompt=False, word_times=True)
# engine-a knows ja; engine-b does not.
A_LANGUAGES: frozenset[str] = frozenset({"en", "pl", "ja"})
B_LANGUAGES: frozenset[str] = frozenset({"en", "pl", "de"})
WORKER_CAPABILITIES: Mapping[str, Capabilities] = {
    A_GPU: A_CAPABILITIES,
    A2_GPU: A_CAPABILITIES,
    B_GPU: B_CAPABILITIES,
    B_NPU: B_CAPABILITIES,
}
WORKER_LANGUAGES: Mapping[str, frozenset[str] | None] = {
    A_GPU: A_LANGUAGES,
    A2_GPU: A_LANGUAGES,
    B_GPU: B_LANGUAGES,
    B_NPU: B_LANGUAGES,
}


def fake_pool(auto_complete: bool = False) -> FakeWorkerPool:
    """Return a fake worker pool with each worker of CONFIGURATIONS."""
    return FakeWorkerPool(WORKER_CAPABILITIES, auto_complete=auto_complete, languages=WORKER_LANGUAGES)


def catalog(pool: FakeWorkerPool | None = None) -> Catalog:
    return Catalog.build(CONFIGURATIONS, MODELS, ALIASES, pool or fake_pool())


@pytest.mark.parametrize(
    ("model", "language", "workers", "max_chunk_s"),
    [
        (A_GPU, None, (A_GPU,), 30),
        (A2_GPU, "ja", (A2_GPU,), 30),
        (B_GPU, None, (B_GPU,), B_MAX_CHUNK_S),
        (B_NPU, "pl", (B_NPU,), B_MAX_CHUNK_S),
        # An alias gives its configuration.
        ("a", None, (A_GPU,), 30),
        ("b", "de", (B_GPU,), B_MAX_CHUNK_S),
        ("default", "ja", (A_GPU,), 30),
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
    assert select(table, A_GPU).request_class is P
    assert select(table, A_GPU, priority=True).request_class is P
    assert select(table, A_GPU, priority=False).request_class is N


def test_the_traits_are_properties_of_the_workers() -> None:
    table = catalog()
    assert [table.configurations[item].primary.no_hallucination for item in WORKERS] == [False, False, True, True]
    assert [table.configurations[item].guard for item in WORKERS] == [None] * 4
    assert table.configurations[B_NPU].primary.traits == ("no_hallucination",)
    assert table.configurations[A_GPU].primary.traits == ()


def test_the_combined_configuration_has_a_primary_and_a_guard() -> None:
    table = catalog()
    selection = select(table, COMBO, "pl", priority=False)
    assert (selection.model_id, selection.configuration_id, selection.request_class) == (COMBO, COMBO, N)
    assert selection.primary.configuration_id == A_GPU
    assert selection.guard is not None and selection.guard.configuration_id == B_NPU
    assert selection.backends == ("GPU", "NPU")
    # The maximum chunk length is the smaller value of the two models.
    assert selection.max_chunk_s == B_MAX_CHUNK_S
    assert table.configurations[COMBO].max_chunk_s == B_MAX_CHUNK_S
    # Each worker must know the language: engine-b does not know ja.
    with pytest.raises(InvalidValueError) as error:
        select(table, COMBO, "ja")
    assert error.value.param == "language"


def test_the_guard_is_the_worker_with_the_trait_no_hallucination_in_each_order() -> None:
    configurations = {**CONFIGURATIONS, COMBO: CombinedConfig(COMBO, (B_GPU, A2_GPU))}
    item = Catalog.build(configurations, MODELS, ALIASES, fake_pool()).configurations[COMBO]
    assert item.primary.configuration_id == A2_GPU
    assert item.guard is not None and item.guard.configuration_id == B_GPU
    assert [worker.configuration_id for worker in item.workers] == [A2_GPU, B_GPU]


@pytest.mark.parametrize(
    "combine",
    [(A_GPU, A2_GPU), (B_GPU, B_NPU), (A_GPU, "a-tiny")],
    ids=["no guard", "two guards", "unknown worker"],
)
def test_build_rejects_a_combined_configuration_without_one_guard_and_one_primary(combine: tuple[str, str]) -> None:
    configurations = {**CONFIGURATIONS, COMBO: CombinedConfig(COMBO, combine)}
    with pytest.raises(ValueError, match=COMBO):
        Catalog.build(configurations, MODELS, ALIASES, fake_pool())


def test_selection_errors_have_the_codes_of_the_design() -> None:
    table = catalog()
    with pytest.raises(ModelNotFoundError) as unknown:
        select(table, "a-tiny")
    with pytest.raises(InvalidValueError) as missing:
        select(table, "")
    with pytest.raises(InvalidValueError) as language:
        select(table, A_GPU, "xx")
    with pytest.raises(InvalidValueError) as alias_language:
        select(table, "b", "ja")
    errors: list[ServiceError] = [unknown.value, missing.value, language.value, alias_language.value]
    assert [(error.status, error.error_type, error.code) for error in errors] == [
        (404, "invalid_request_error", "model_not_found"),
        (400, "invalid_request_error", "invalid_value"),
        (400, "invalid_request_error", "invalid_value"),
        (400, "invalid_request_error", "invalid_value"),
    ]
    assert [error.param for error in errors] == ["model", "model", "language", "language"]


@pytest.mark.parametrize("model", ["auto", "Default", "a-gpu-2"])
def test_unknown_values_of_model_are_not_found(model: str) -> None:
    with pytest.raises(ModelNotFoundError):
        select(catalog(), model)


def test_the_errors_of_model_come_before_the_errors_of_the_language() -> None:
    table = catalog()
    with pytest.raises(ModelNotFoundError):
        select(table, "a-tiny", "xx")
    with pytest.raises(InvalidValueError) as empty:
        select(table, "", "xx")
    assert empty.value.param == "model"


def test_build_rejects_a_worker_configuration_with_no_worker() -> None:
    with pytest.raises(ValueError):
        Catalog.build(CONFIGURATIONS, MODELS, ALIASES, FakeWorkerPool({A_GPU: A_CAPABILITIES}))


def test_build_rejects_an_alias_of_an_unknown_configuration_and_a_model_with_no_max_chunk_s() -> None:
    with pytest.raises(ValueError, match="alias"):
        Catalog.build(CONFIGURATIONS, MODELS, {**ALIASES, "large": "a2"}, fake_pool())
    models = {**MODELS, "model-a": ModelSource("model-a", "repo/model-a", "0" * 40, None)}
    with pytest.raises(ValueError, match="max_chunk_s"):
        Catalog.build(CONFIGURATIONS, models, ALIASES, fake_pool())
