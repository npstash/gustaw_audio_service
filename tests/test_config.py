"""Tests of the load and the validation of the configuration."""

import copy
from collections.abc import Callable
from pathlib import Path

import pytest
from ruamel.yaml import YAML

import fake_engine
from gustaw_audio_service.config import (
    CONFIG_FILE,
    CONFIG_FOLDER,
    CombinedConfig,
    DEFAULT_CONFIG_PATH,
    Config,
    ConfigError,
    load_config,
    parse_config,
    select_config_path,
    user_config_path,
)
from gustaw_audio_service.worker.engine import EngineProvider

Data = dict[str, object]

# The key of the model of the voice activity detector in the test data.
VAD_TEST_MODEL: str = "vad-model"


def _default_data() -> Data:
    data: object = YAML(typ="safe").load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _test_data() -> Data:
    """Return the default file with fake engines and neutral configurations, aliases and models.

    engine-a runs only on the GPU. engine-b runs on each backend and has the chunk limit
    CHUNK_LIMIT_S of fake_engine. The model of engine-b has the trait no_hallucination.
    """
    data = copy.deepcopy(_default_data())
    data["engines"] = {
        "engine-a": {"provider": "fake_engine:FakeGpuEngine"},
        "engine-b": {"provider": "fake_engine:FakeLimitedEngine"},
    }
    data["configurations"] = {
        "a-gpu": {"engine": "engine-a", "model": "model-a", "backend": "GPU"},
        "a2-gpu": {"engine": "engine-a", "model": "model-a2", "backend": "GPU"},
        "b-gpu": {"engine": "engine-b", "model": "model-b", "backend": "GPU", "runtime_layer_caching": False},
        "b-npu": {"engine": "engine-b", "model": "model-b", "backend": "NPU"},
        "combo": {"combine": ["a-gpu", "b-npu"]},
    }
    data["aliases"] = {"a": "a-gpu", "b": "b-gpu", "default": "a-gpu"}
    models = _section(data, "models")
    vad_key = _section(data, "split")["vad_model"]
    assert isinstance(vad_key, str)
    vad = models[vad_key]
    models.clear()
    _section(data, "split")["vad_model"] = VAD_TEST_MODEL
    models.update(
        {
            "model-a": {"repo": "test/model-a", "revision": "1" * 40, "max_chunk_s": 30},
            "model-a2": {"repo": "test/model-a2", "revision": "2" * 40, "max_chunk_s": 30},
            "model-b": {
                "repo": "test/model-b",
                "revision": "3" * 40,
                "traits": ["no_hallucination"],
                "max_chunk_s": fake_engine.CHUNK_LIMIT_S,
            },
            VAD_TEST_MODEL: vad,
        }
    )
    return data


def _section(data: Data, *keys: str) -> Data:
    value: object = data
    for key in keys:
        assert isinstance(value, dict)
        value = value[key]
    assert isinstance(value, dict)
    return value


def test_default_config_has_the_design_defaults() -> None:
    config = load_config()
    assert config.server.host == "127.0.0.1"
    assert config.server.port == 38445
    assert config.workers.chunk_timeout_s == 300
    assert config.workers.runtime_layer_caching is True
    assert config.aliases == {
        "whisper": "whisper-turbo-gpu",
        "parakeet": "parakeet-gpu",
        "default": "whisper-turbo-gpu",
    }
    assert (config.requests.limit, config.requests.non_priority_limit, config.requests.retry_after_s) == (8, 4, 5)
    assert (config.requests.max_memory_mb, config.requests.priority_memory_reserve_mb) == (4096, 100)
    assert config.scheduler.priority_grace_s == 60
    assert (config.decode.concurrency, config.decode.max_upload_mb) == (1, 300)
    assert (config.split.overlap_s, config.split.min_silence_s, config.split.vad_device) == (4, 0.3, "CPU")
    assert config.merge.min_match_words == 2
    assert config.preprocess.margin_s == 0.2
    assert (config.repetition.words, config.repetition.max) == (6, 3)
    assert config.combine.guard_gap_s == 1
    assert config.jobs.result_ttl_s == 3600
    assert (config.speakers.provider, config.speakers.min_sample_s) == ("none", 3)
    assert config.persona_db.url == "http://127.0.0.1:38446"


def test_default_config_has_the_design_configurations() -> None:
    config = load_config()
    expected = {
        "whisper-turbo-gpu": ("whisper-large-v3-turbo", "GPU"),
        "whisper-large-v3-gpu": ("whisper-large-v3", "GPU"),
        "parakeet-gpu": ("parakeet-tdt-0.6b-v3", "GPU"),
        "parakeet-npu": ("parakeet-tdt-0.6b-v3", "NPU"),
    }
    # The order of the file is the order of the configurations.
    assert list(config.configurations) == [*expected, "whisper-turbo-parakeet-combo"]
    assert list(config.worker_configurations) == list(expected)
    assert config.combined_configurations == {
        "whisper-turbo-parakeet-combo": CombinedConfig(
            "whisper-turbo-parakeet-combo", ("whisper-turbo-gpu", "parakeet-npu")
        )
    }
    for config_id, values in expected.items():
        item = config.worker_configurations[config_id]
        assert (item.model, item.backend) == values
        assert item.backend in config.engines[item.engine].provider.backends()
    # The configurations of one model have one engine; the two models of the combined configuration have two engines.
    workers = config.worker_configurations
    assert workers["whisper-turbo-gpu"].engine == workers["whisper-large-v3-gpu"].engine
    assert workers["parakeet-gpu"].engine == workers["parakeet-npu"].engine
    assert workers["whisper-turbo-gpu"].engine != workers["parakeet-npu"].engine
    assert all(issubclass(engine.provider, EngineProvider) for engine in config.engines.values())
    # Only parakeet-gpu has the OpenVINO model cache off (DESIGN, section 11).
    caching = {item.id: config.workers.caching(item) for item in config.worker_configurations.values()}
    assert caching == {
        "whisper-turbo-gpu": True,
        "whisper-large-v3-gpu": True,
        "parakeet-gpu": False,
        "parakeet-npu": True,
    }
    models = {
        "whisper-large-v3-turbo": ((), 30),
        "whisper-large-v3": ((), 30),
        "parakeet-tdt-0.6b-v3": (("no_hallucination",), 30),
        "silero-vad": ((), None),
    }
    assert {name: (model.traits, model.max_chunk_s) for name, model in config.models.items()} == models
    guard_model = config.models["parakeet-tdt-0.6b-v3"]
    assert (guard_model.repo, guard_model.revision) == (
        "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce",
    )
    assert guard_model.files == (
        "encoder-model.onnx",
        "encoder-model.onnx.data",
        "decoder_joint-model.onnx",
        "vocab.txt",
        "config.json",
    )


def test_default_config_pins_each_model_to_a_commit() -> None:
    config = load_config()
    assert config.split.vad_model == "silero-vad"
    assert config.models["silero-vad"].repo == "istupakov/silero-vad-onnx"
    assert config.models["silero-vad"].files == ("silero_vad_op18_ifless.onnx",)
    for model in config.models.values():
        assert len(model.revision) == 40
        int(model.revision, 16)


def test_config_is_frozen() -> None:
    config = load_config()
    with pytest.raises(AttributeError):
        config.server.port = 1  # type: ignore[misc]


def _break_unknown_top_key(data: Data) -> None:
    data["extra"] = 1


def _break_unknown_nested_key(data: Data) -> None:
    _section(data, "server")["extra"] = 1


def _break_missing_key(data: Data) -> None:
    del _section(data, "requests")["limit"]


def _break_port_type(data: Data) -> None:
    _section(data, "server")["port"] = "38445"


def _break_port_range(data: Data) -> None:
    _section(data, "server")["port"] = 70000


def _break_bool_as_integer(data: Data) -> None:
    _section(data, "requests")["limit"] = True


def _break_negative_number(data: Data) -> None:
    _section(data, "split")["overlap_s"] = -1


def _break_zero_number(data: Data) -> None:
    _section(data, "workers")["chunk_timeout_s"] = 0


def _break_engine(data: Data) -> None:
    _section(data, "configurations", "a-gpu")["engine"] = "engine-unknown"


def _break_backend(data: Data) -> None:
    _section(data, "configurations", "a-gpu")["backend"] = "CPU"


def _break_backend_of_the_provider(data: Data) -> None:
    # The provider of engine-a runs only on the GPU.
    _section(data, "configurations", "a-gpu")["backend"] = "NPU"


def _break_unknown_configuration_key(data: Data) -> None:
    _section(data, "configurations", "a-gpu")["quality"] = "fast"


def _break_worker_without_engine(data: Data) -> None:
    del _section(data, "configurations", "b-gpu")["engine"]


def _break_worker_without_model(data: Data) -> None:
    del _section(data, "configurations", "b-gpu")["model"]


def _break_worker_without_backend(data: Data) -> None:
    del _section(data, "configurations", "a-gpu")["backend"]


def _break_missing_max_chunk_s(data: Data) -> None:
    del _section(data, "models", "model-b")["max_chunk_s"]


def _break_traits_type(data: Data) -> None:
    _section(data, "models", "model-a2")["traits"] = "accurate"


def _break_model_reference(data: Data) -> None:
    _section(data, "configurations", "a-gpu")["model"] = "unknown"


def _break_alias_with_a_configuration_id(data: Data) -> None:
    _section(data, "aliases")["b-npu"] = "b-gpu"


def _break_alias_of_an_unknown_configuration(data: Data) -> None:
    _section(data, "aliases")["a"] = "a-tiny"


def _break_alias_of_an_alias(data: Data) -> None:
    _section(data, "aliases")["first"] = "a"


def _break_no_default_alias(data: Data) -> None:
    del _section(data, "aliases")["default"]


def _break_no_aliases(data: Data) -> None:
    del data["aliases"]


def _break_alias_type(data: Data) -> None:
    _section(data, "aliases")["default"] = ["a-gpu"]


def _break_no_configurations(data: Data) -> None:
    data["configurations"] = {}


def _combo(data: Data) -> Data:
    return _section(data, "configurations", "combo")


def _break_combine_with_one_id(data: Data) -> None:
    _combo(data)["combine"] = ["a-gpu"]


def _break_combine_with_three_ids(data: Data) -> None:
    _combo(data)["combine"] = ["a-gpu", "b-npu", "b-gpu"]


def _break_combine_type(data: Data) -> None:
    _combo(data)["combine"] = "a-gpu"


def _break_combine_of_an_unknown_configuration(data: Data) -> None:
    _combo(data)["combine"] = ["a-gpu", "b-tpu"]


def _break_combine_of_a_combined_configuration(data: Data) -> None:
    _section(data, "configurations")["combo-2"] = {"combine": ["combo", "b-npu"]}


def _break_combine_on_one_backend(data: Data) -> None:
    _combo(data)["combine"] = ["a-gpu", "b-gpu"]


def _break_combine_with_two_guards(data: Data) -> None:
    _combo(data)["combine"] = ["b-gpu", "b-npu"]


def _break_combine_with_no_guard(data: Data) -> None:
    del _section(data, "models", "model-b")["traits"]


def _break_caching_on_a_combined_configuration(data: Data) -> None:
    _combo(data)["runtime_layer_caching"] = False


def _break_engine_on_a_combined_configuration(data: Data) -> None:
    _combo(data)["engine"] = "engine-a"


def _break_only_combined_configurations(data: Data) -> None:
    data["configurations"] = {"combo": {"combine": ["a-gpu", "b-npu"]}}
    data["aliases"] = {"default": "combo"}


def _break_repetition_words_zero(data: Data) -> None:
    _section(data, "repetition")["words"] = 0


def _break_repetition_max_type(data: Data) -> None:
    _section(data, "repetition")["max"] = 3.5


def _break_missing_repetition(data: Data) -> None:
    del data["repetition"]


def _break_negative_margin(data: Data) -> None:
    _section(data, "preprocess")["margin_s"] = -0.1


def _break_missing_preprocess(data: Data) -> None:
    del data["preprocess"]


def _break_guard_gap_zero(data: Data) -> None:
    _section(data, "combine")["guard_gap_s"] = 0


def _break_missing_combine(data: Data) -> None:
    del data["combine"]


def _break_short_revision(data: Data) -> None:
    _section(data, "models", "model-a2")["revision"] = "main"


def _break_missing_vad(data: Data) -> None:
    del _section(data, "models")[VAD_TEST_MODEL]


def _break_missing_vad_model_key(data: Data) -> None:
    del _section(data, "split")["vad_model"]


def _break_files_type(data: Data) -> None:
    _section(data, "models", VAD_TEST_MODEL)["files"] = "model.onnx"


def _break_unknown_section_selection(data: Data) -> None:
    data["selection"] = {"default_config": "a-gpu"}


def _break_configuration_with_only_the_engine(data: Data) -> None:
    _section(data, "configurations")["a"] = {"engine": "engine-a"}


def _break_request_limits(data: Data) -> None:
    _section(data, "requests")["non_priority_limit"] = 9


def _break_memory_reserve(data: Data) -> None:
    _section(data, "requests")["priority_memory_reserve_mb"] = _section(data, "requests")["max_memory_mb"]


def _break_missing_max_memory(data: Data) -> None:
    del _section(data, "requests")["max_memory_mb"]


def _break_unknown_requests_key(data: Data) -> None:
    _section(data, "requests")["max_total_audio_s"] = 32400


def _break_chunk_limit(data: Data) -> None:
    # The provider of engine-b has the chunk limit CHUNK_LIMIT_S.
    _section(data, "models", "model-b")["max_chunk_s"] = fake_engine.CHUNK_LIMIT_S + 0.5


def _break_missing_engines(data: Data) -> None:
    del data["engines"]


def _break_engine_without_provider(data: Data) -> None:
    _section(data, "engines", "engine-a").clear()


def _break_unknown_engine_key(data: Data) -> None:
    _section(data, "engines", "engine-a")["backends"] = ["GPU"]


def _break_provider_without_class(data: Data) -> None:
    _section(data, "engines", "engine-a")["provider"] = "fake_engine"


def _break_provider_of_an_unknown_module(data: Data) -> None:
    _section(data, "engines", "engine-a")["provider"] = "no_such_module:FakeEngine"


def _break_provider_of_an_unknown_class(data: Data) -> None:
    _section(data, "engines", "engine-a")["provider"] = "fake_engine:NoSuchEngine"


def _break_provider_that_is_not_an_engine_provider(data: Data) -> None:
    _section(data, "engines", "engine-a")["provider"] = "fake_engine:Path"


def _break_abstract_provider(data: Data) -> None:
    _section(data, "engines", "engine-a")["provider"] = "gustaw_audio_service.worker.engine:EngineProvider"


def _break_caching_type(data: Data) -> None:
    _section(data, "configurations", "b-gpu")["runtime_layer_caching"] = "no"


def _break_workers_caching_type(data: Data) -> None:
    _section(data, "workers")["runtime_layer_caching"] = 1


def _break_missing_workers_caching(data: Data) -> None:
    del _section(data, "workers")["runtime_layer_caching"]


def _break_root_type(data: Data) -> None:
    data.clear()


BREAKS: list[Callable[[Data], None]] = [
    _break_unknown_top_key,
    _break_unknown_nested_key,
    _break_missing_key,
    _break_port_type,
    _break_port_range,
    _break_bool_as_integer,
    _break_negative_number,
    _break_zero_number,
    _break_engine,
    _break_backend,
    _break_backend_of_the_provider,
    _break_unknown_configuration_key,
    _break_worker_without_engine,
    _break_worker_without_model,
    _break_worker_without_backend,
    _break_missing_max_chunk_s,
    _break_traits_type,
    _break_model_reference,
    _break_alias_with_a_configuration_id,
    _break_alias_of_an_unknown_configuration,
    _break_alias_of_an_alias,
    _break_no_default_alias,
    _break_no_aliases,
    _break_alias_type,
    _break_no_configurations,
    _break_combine_with_one_id,
    _break_combine_with_three_ids,
    _break_combine_type,
    _break_combine_of_an_unknown_configuration,
    _break_combine_of_a_combined_configuration,
    _break_combine_on_one_backend,
    _break_combine_with_two_guards,
    _break_combine_with_no_guard,
    _break_caching_on_a_combined_configuration,
    _break_engine_on_a_combined_configuration,
    _break_only_combined_configurations,
    _break_repetition_words_zero,
    _break_repetition_max_type,
    _break_missing_repetition,
    _break_negative_margin,
    _break_missing_preprocess,
    _break_guard_gap_zero,
    _break_missing_combine,
    _break_short_revision,
    _break_missing_vad,
    _break_missing_vad_model_key,
    _break_files_type,
    _break_unknown_section_selection,
    _break_configuration_with_only_the_engine,
    _break_request_limits,
    _break_memory_reserve,
    _break_missing_max_memory,
    _break_unknown_requests_key,
    _break_chunk_limit,
    _break_missing_engines,
    _break_engine_without_provider,
    _break_unknown_engine_key,
    _break_provider_without_class,
    _break_provider_of_an_unknown_module,
    _break_provider_of_an_unknown_class,
    _break_provider_that_is_not_an_engine_provider,
    _break_abstract_provider,
    _break_caching_type,
    _break_workers_caching_type,
    _break_missing_workers_caching,
    _break_root_type,
]


@pytest.mark.parametrize("break_data", BREAKS, ids=[item.__name__.removeprefix("_break_") for item in BREAKS])
def test_invalid_config_raises_config_error(break_data: Callable[[Data], None]) -> None:
    data = _test_data()
    break_data(data)
    with pytest.raises(ConfigError):
        parse_config(data)


def test_zero_grace_and_zero_margin_are_valid() -> None:
    data = _test_data()
    _section(data, "scheduler")["priority_grace_s"] = 0
    _section(data, "preprocess")["margin_s"] = 0
    config: Config = parse_config(data)
    assert config.scheduler.priority_grace_s == 0
    assert config.preprocess.margin_s == 0


def test_the_chunk_limit_of_a_provider_applies_only_to_its_engine() -> None:
    data = _test_data()
    _section(data, "models", "model-b")["max_chunk_s"] = fake_engine.CHUNK_LIMIT_S
    _section(data, "models", "model-a")["max_chunk_s"] = 40
    config = parse_config(data)
    assert config.models["model-b"].max_chunk_s == fake_engine.CHUNK_LIMIT_S
    assert config.models["model-a"].max_chunk_s == 40


def test_engines_give_the_class_of_each_provider() -> None:
    config = parse_config(_test_data())
    assert {name: engine.provider for name, engine in config.engines.items()} == {
        "engine-a": fake_engine.FakeGpuEngine,
        "engine-b": fake_engine.FakeLimitedEngine,
    }
    assert config.worker_configurations["b-npu"].engine == "engine-b"


def test_traits_are_optional_and_an_unused_model_needs_no_max_chunk_s() -> None:
    data = _test_data()
    # The default file gives model-a no key traits.
    assert "traits" not in _section(data, "models", "model-a")
    _section(data, "models", "model-a2")["traits"] = []
    _section(data, "models")["unused"] = {"repo": "a/b", "revision": "0" * 40}
    config = parse_config(data)
    assert config.models["model-a"].traits == ()
    assert config.models["model-a2"].traits == ()
    assert (config.models["unused"].traits, config.models["unused"].max_chunk_s) == ((), None)


def test_a_worker_configuration_can_replace_runtime_layer_caching() -> None:
    data = _test_data()
    _section(data, "workers")["runtime_layer_caching"] = False
    _section(data, "configurations", "b-npu")["runtime_layer_caching"] = True
    config = parse_config(data)
    values = {item.id: config.workers.caching(item) for item in config.worker_configurations.values()}
    assert values == {
        "a-gpu": False,
        "a2-gpu": False,
        "b-gpu": False,
        "b-npu": True,
    }
    assert config.worker_configurations["a-gpu"].runtime_layer_caching is None


def test_aliases_keep_the_order_of_the_file_and_can_name_each_configuration() -> None:
    data = _test_data()
    _section(data, "aliases")["default"] = "combo"
    _section(data, "aliases")["large"] = "a2-gpu"
    config = parse_config(data)
    assert config.aliases == {
        "a": "a-gpu",
        "b": "b-gpu",
        "default": "combo",
        "large": "a2-gpu",
    }
    assert list(config.aliases) == ["a", "b", "default", "large"]


def test_the_guard_of_a_combined_configuration_can_be_first() -> None:
    data = _test_data()
    _combo(data)["combine"] = ["b-npu", "a2-gpu"]
    config = parse_config(data)
    combined = config.combined_configurations["combo"]
    assert combined.combine == ("b-npu", "a2-gpu")


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")


def test_bad_yaml_raises_config_error(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("server: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(path)


def test_user_config_path_uses_xdg_config_home(tmp_path: Path) -> None:
    environ = {"XDG_CONFIG_HOME": str(tmp_path / "xdg"), "HOME": str(tmp_path / "home")}
    assert user_config_path(environ) == tmp_path / "xdg" / CONFIG_FOLDER / CONFIG_FILE


def test_user_config_path_falls_back_to_home(tmp_path: Path) -> None:
    expected = tmp_path / ".config" / CONFIG_FOLDER / CONFIG_FILE
    assert user_config_path({"HOME": str(tmp_path)}) == expected
    assert user_config_path({"XDG_CONFIG_HOME": "", "HOME": str(tmp_path)}) == expected
    assert user_config_path({"XDG_CONFIG_HOME": "relative", "HOME": str(tmp_path)}) == expected


def test_user_config_path_without_an_absolute_folder_is_none() -> None:
    assert user_config_path({}) is None
    assert user_config_path({"XDG_CONFIG_HOME": "relative", "HOME": "relative"}) is None


def _write_user_config(base: Path) -> Path:
    path = base / CONFIG_FOLDER / CONFIG_FILE
    path.parent.mkdir(parents=True)
    path.write_text(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def test_select_config_path_uses_the_user_file_if_it_exists(tmp_path: Path) -> None:
    environ = {"XDG_CONFIG_HOME": str(tmp_path)}
    assert select_config_path(None, environ) == DEFAULT_CONFIG_PATH
    # A folder without config.yaml selects the default file.
    (tmp_path / CONFIG_FOLDER).mkdir()
    assert select_config_path(None, environ) == DEFAULT_CONFIG_PATH
    user = _write_user_config(tmp_path / "with-file")
    assert select_config_path(None, {"XDG_CONFIG_HOME": str(tmp_path / "with-file")}) == user


def test_select_config_path_prefers_the_explicit_file(tmp_path: Path) -> None:
    _write_user_config(tmp_path)
    explicit = tmp_path / "other.yaml"
    assert select_config_path(explicit, {"XDG_CONFIG_HOME": str(tmp_path)}) == explicit


def test_select_config_path_without_a_folder_uses_the_default() -> None:
    assert select_config_path(None, {}) == DEFAULT_CONFIG_PATH
