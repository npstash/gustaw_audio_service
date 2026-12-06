"""Tests of the load and the validation of the configuration."""

import copy
from collections.abc import Callable
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from gustaw_audio_service.config import (
    CONFIG_FILE,
    CONFIG_FOLDER,
    CombinedConfig,
    DEFAULT_CONFIG_PATH,
    VAD_MODEL,
    Config,
    ConfigError,
    load_config,
    parse_config,
    select_config_path,
    user_config_path,
)

Data = dict[str, object]


def _default_data() -> Data:
    data: object = YAML(typ="safe").load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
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
        "whisper-turbo-gpu": ("whisper", "whisper-large-v3-turbo", "GPU"),
        "whisper-large-v3-gpu": ("whisper", "whisper-large-v3", "GPU"),
        "parakeet-gpu": ("parakeet", "parakeet-tdt-0.6b-v3", "GPU"),
        "parakeet-npu": ("parakeet", "parakeet-tdt-0.6b-v3", "NPU"),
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
        assert (item.engine, item.model, item.backend) == values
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
        VAD_MODEL: ((), None),
    }
    assert {name: (model.traits, model.max_chunk_s) for name, model in config.models.items()} == models
    parakeet = config.models["parakeet-tdt-0.6b-v3"]
    assert (parakeet.repo, parakeet.revision) == (
        "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce",
    )
    assert parakeet.files == (
        "encoder-model.onnx",
        "encoder-model.onnx.data",
        "decoder_joint-model.onnx",
        "vocab.txt",
        "config.json",
    )


def test_default_config_pins_each_model_to_a_commit() -> None:
    config = load_config()
    assert VAD_MODEL in config.models
    assert config.models[VAD_MODEL].repo == "istupakov/silero-vad-onnx"
    assert config.models[VAD_MODEL].files == ("silero_vad_op18_ifless.onnx",)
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
    _section(data, "configurations", "whisper-turbo-gpu")["engine"] = "vosk"


def _break_backend(data: Data) -> None:
    _section(data, "configurations", "whisper-turbo-gpu")["backend"] = "CPU"


def _break_whisper_on_npu(data: Data) -> None:
    _section(data, "configurations", "whisper-turbo-gpu")["backend"] = "NPU"


def _break_old_quality_key(data: Data) -> None:
    _section(data, "configurations", "whisper-turbo-gpu")["quality"] = "fast"


def _break_worker_without_engine(data: Data) -> None:
    del _section(data, "configurations", "parakeet-gpu")["engine"]


def _break_worker_without_model(data: Data) -> None:
    del _section(data, "configurations", "parakeet-gpu")["model"]


def _break_worker_without_backend(data: Data) -> None:
    del _section(data, "configurations", "whisper-turbo-gpu")["backend"]


def _break_missing_max_chunk_s(data: Data) -> None:
    del _section(data, "models", "parakeet-tdt-0.6b-v3")["max_chunk_s"]


def _break_traits_type(data: Data) -> None:
    _section(data, "models", "whisper-large-v3")["traits"] = "accurate"


def _break_model_reference(data: Data) -> None:
    _section(data, "configurations", "whisper-turbo-gpu")["model"] = "unknown"


def _break_alias_with_a_configuration_id(data: Data) -> None:
    _section(data, "aliases")["parakeet-npu"] = "parakeet-gpu"


def _break_alias_of_an_unknown_configuration(data: Data) -> None:
    _section(data, "aliases")["whisper"] = "whisper-tiny"


def _break_alias_of_an_alias(data: Data) -> None:
    _section(data, "aliases")["turbo"] = "whisper"


def _break_no_default_alias(data: Data) -> None:
    del _section(data, "aliases")["default"]


def _break_no_aliases(data: Data) -> None:
    del data["aliases"]


def _break_alias_type(data: Data) -> None:
    _section(data, "aliases")["default"] = ["whisper-turbo-gpu"]


def _break_no_configurations(data: Data) -> None:
    data["configurations"] = {}


def _combo(data: Data) -> Data:
    return _section(data, "configurations", "whisper-turbo-parakeet-combo")


def _break_combine_with_one_id(data: Data) -> None:
    _combo(data)["combine"] = ["whisper-turbo-gpu"]


def _break_combine_with_three_ids(data: Data) -> None:
    _combo(data)["combine"] = ["whisper-turbo-gpu", "parakeet-npu", "parakeet-gpu"]


def _break_combine_type(data: Data) -> None:
    _combo(data)["combine"] = "whisper-turbo-gpu"


def _break_combine_of_an_unknown_configuration(data: Data) -> None:
    _combo(data)["combine"] = ["whisper-turbo-gpu", "parakeet-tpu"]


def _break_combine_of_a_combined_configuration(data: Data) -> None:
    _section(data, "configurations")["combo-2"] = {"combine": ["whisper-turbo-parakeet-combo", "parakeet-npu"]}


def _break_combine_on_one_backend(data: Data) -> None:
    _combo(data)["combine"] = ["whisper-turbo-gpu", "parakeet-gpu"]


def _break_combine_with_two_guards(data: Data) -> None:
    _combo(data)["combine"] = ["parakeet-gpu", "parakeet-npu"]


def _break_combine_with_no_guard(data: Data) -> None:
    del _section(data, "models", "parakeet-tdt-0.6b-v3")["traits"]


def _break_caching_on_a_combined_configuration(data: Data) -> None:
    _combo(data)["runtime_layer_caching"] = False


def _break_engine_on_a_combined_configuration(data: Data) -> None:
    _combo(data)["engine"] = "whisper"


def _break_only_combined_configurations(data: Data) -> None:
    data["configurations"] = {"combo": {"combine": ["whisper-turbo-gpu", "parakeet-npu"]}}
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
    _section(data, "models", "whisper-large-v3")["revision"] = "main"


def _break_missing_vad(data: Data) -> None:
    del _section(data, "models")[VAD_MODEL]


def _break_files_type(data: Data) -> None:
    _section(data, "models", VAD_MODEL)["files"] = "silero_vad_op18_ifless.onnx"


def _break_old_selection_section(data: Data) -> None:
    data["selection"] = {"default_config": "whisper-turbo-gpu"}


def _break_old_configuration_with_open_parts(data: Data) -> None:
    _section(data, "configurations")["whisper"] = {"engine": "whisper"}


def _break_request_limits(data: Data) -> None:
    _section(data, "requests")["non_priority_limit"] = 9


def _break_memory_reserve(data: Data) -> None:
    _section(data, "requests")["priority_memory_reserve_mb"] = _section(data, "requests")["max_memory_mb"]


def _break_missing_max_memory(data: Data) -> None:
    del _section(data, "requests")["max_memory_mb"]


def _break_old_max_total_audio(data: Data) -> None:
    _section(data, "requests")["max_total_audio_s"] = 32400


def _break_parakeet_window(data: Data) -> None:
    _section(data, "models", "parakeet-tdt-0.6b-v3")["max_chunk_s"] = 30.5


def _break_caching_type(data: Data) -> None:
    _section(data, "configurations", "parakeet-gpu")["runtime_layer_caching"] = "no"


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
    _break_whisper_on_npu,
    _break_old_quality_key,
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
    _break_files_type,
    _break_old_selection_section,
    _break_old_configuration_with_open_parts,
    _break_request_limits,
    _break_memory_reserve,
    _break_missing_max_memory,
    _break_old_max_total_audio,
    _break_parakeet_window,
    _break_caching_type,
    _break_workers_caching_type,
    _break_missing_workers_caching,
    _break_root_type,
]


@pytest.mark.parametrize("break_data", BREAKS, ids=[item.__name__.removeprefix("_break_") for item in BREAKS])
def test_invalid_config_raises_config_error(break_data: Callable[[Data], None]) -> None:
    data = copy.deepcopy(_default_data())
    break_data(data)
    with pytest.raises(ConfigError):
        parse_config(data)


def test_zero_grace_and_zero_margin_are_valid() -> None:
    data = copy.deepcopy(_default_data())
    _section(data, "scheduler")["priority_grace_s"] = 0
    _section(data, "preprocess")["margin_s"] = 0
    config: Config = parse_config(data)
    assert config.scheduler.priority_grace_s == 0
    assert config.preprocess.margin_s == 0


def test_parakeet_window_limits_only_parakeet() -> None:
    data = copy.deepcopy(_default_data())
    _section(data, "models", "parakeet-tdt-0.6b-v3")["max_chunk_s"] = 20
    _section(data, "models", "whisper-large-v3-turbo")["max_chunk_s"] = 40
    config = parse_config(data)
    assert config.models["parakeet-tdt-0.6b-v3"].max_chunk_s == 20
    assert config.models["whisper-large-v3-turbo"].max_chunk_s == 40


def test_traits_are_optional_and_an_unused_model_needs_no_max_chunk_s() -> None:
    data = copy.deepcopy(_default_data())
    # The default file gives whisper-large-v3-turbo no key traits.
    assert "traits" not in _section(data, "models", "whisper-large-v3-turbo")
    _section(data, "models", "whisper-large-v3")["traits"] = []
    _section(data, "models")["unused"] = {"repo": "a/b", "revision": "0" * 40}
    config = parse_config(data)
    assert config.models["whisper-large-v3-turbo"].traits == ()
    assert config.models["whisper-large-v3"].traits == ()
    assert (config.models["unused"].traits, config.models["unused"].max_chunk_s) == ((), None)


def test_a_worker_configuration_can_replace_runtime_layer_caching() -> None:
    data = copy.deepcopy(_default_data())
    _section(data, "workers")["runtime_layer_caching"] = False
    _section(data, "configurations", "parakeet-npu")["runtime_layer_caching"] = True
    config = parse_config(data)
    values = {item.id: config.workers.caching(item) for item in config.worker_configurations.values()}
    assert values == {
        "whisper-turbo-gpu": False,
        "whisper-large-v3-gpu": False,
        "parakeet-gpu": False,
        "parakeet-npu": True,
    }
    assert config.worker_configurations["whisper-turbo-gpu"].runtime_layer_caching is None


def test_aliases_keep_the_order_of_the_file_and_can_name_each_configuration() -> None:
    data = copy.deepcopy(_default_data())
    _section(data, "aliases")["default"] = "whisper-turbo-parakeet-combo"
    _section(data, "aliases")["large"] = "whisper-large-v3-gpu"
    config = parse_config(data)
    assert config.aliases == {
        "whisper": "whisper-turbo-gpu",
        "parakeet": "parakeet-gpu",
        "default": "whisper-turbo-parakeet-combo",
        "large": "whisper-large-v3-gpu",
    }
    assert list(config.aliases) == ["whisper", "parakeet", "default", "large"]


def test_the_guard_of_a_combined_configuration_can_be_first() -> None:
    data = copy.deepcopy(_default_data())
    _combo(data)["combine"] = ["parakeet-npu", "whisper-large-v3-gpu"]
    config = parse_config(data)
    combined = config.combined_configurations["whisper-turbo-parakeet-combo"]
    assert combined.combine == ("parakeet-npu", "whisper-large-v3-gpu")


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
