"""Tests of the load and the validation of the configuration."""

import copy
from collections.abc import Callable
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from gustaw_audio_service.config import (
    CONFIG_FILE,
    CONFIG_FOLDER,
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
    assert config.selection.default_config == "whisper"
    assert (config.requests.limit, config.requests.non_priority_limit, config.requests.retry_after_s) == (8, 4, 5)
    assert (config.requests.max_memory_mb, config.requests.priority_memory_reserve_mb) == (4096, 100)
    assert config.scheduler.priority_grace_s == 60
    assert (config.decode.concurrency, config.decode.max_upload_mb) == (1, 300)
    assert (config.split.overlap_s, config.split.min_silence_s, config.split.vad_device) == (4, 0.3, "CPU")
    assert config.merge.min_match_words == 2
    assert config.jobs.result_ttl_s == 3600
    assert (config.speakers.provider, config.speakers.min_sample_s) == ("none", 3)
    assert config.persona_db.url == "http://127.0.0.1:38446"


def test_default_config_has_the_design_configurations() -> None:
    config = load_config()
    expected = {
        "whisper-turbo-gpu": ("whisper", "whisper-large-v3-turbo", "GPU", True),
        "whisper-large-v3-gpu": ("whisper", "whisper-large-v3", "GPU", True),
        "parakeet-gpu": ("parakeet", "parakeet-tdt-0.6b-v3", "GPU", True),
        "parakeet-npu": ("parakeet", "parakeet-tdt-0.6b-v3", "NPU", True),
        "whisper": ("whisper", None, None, False),
        "parakeet": ("parakeet", "parakeet-tdt-0.6b-v3", None, False),
    }
    # The order of the file is the order of the configurations.
    assert list(config.configurations) == list(expected)
    for config_id, values in expected.items():
        item = config.configurations[config_id]
        assert (item.engine, item.model, item.backend, item.is_worker) == values
    # Only parakeet-gpu has the OpenVINO model cache off (DESIGN, section 11).
    caching = {item.id: config.workers.caching(item) for item in config.configurations.values() if item.is_worker}
    assert caching == {
        "whisper-turbo-gpu": True,
        "whisper-large-v3-gpu": True,
        "parakeet-gpu": False,
        "parakeet-npu": True,
    }
    models = {
        "whisper-large-v3-turbo": (("fast",), 30),
        "whisper-large-v3": (("accurate",), 30),
        "parakeet-tdt-0.6b-v3": (("fast", "no_hallucination"), 30),
        VAD_MODEL: (None, None),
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


def _break_model_without_engine(data: Data) -> None:
    del _section(data, "configurations", "parakeet")["engine"]


def _break_missing_traits(data: Data) -> None:
    del _section(data, "models", "whisper-large-v3")["traits"]


def _break_missing_max_chunk_s(data: Data) -> None:
    del _section(data, "models", "parakeet-tdt-0.6b-v3")["max_chunk_s"]


def _break_traits_type(data: Data) -> None:
    _section(data, "models", "whisper-large-v3")["traits"] = "accurate"


def _break_trait_with_a_fixed_label(data: Data) -> None:
    _section(data, "models", "whisper-large-v3")["traits"] = ["priority"]


def _break_model_reference(data: Data) -> None:
    _section(data, "configurations", "whisper-turbo-gpu")["model"] = "unknown"


def _break_auto_id(data: Data) -> None:
    configurations = _section(data, "configurations")
    configurations["auto"] = configurations["whisper-turbo-gpu"]


def _break_default_id(data: Data) -> None:
    configurations = _section(data, "configurations")
    configurations["default"] = {"engine": "whisper"}


def _break_no_configurations(data: Data) -> None:
    data["configurations"] = {}


def _break_short_revision(data: Data) -> None:
    _section(data, "models", "whisper-large-v3")["revision"] = "main"


def _break_missing_vad(data: Data) -> None:
    del _section(data, "models")[VAD_MODEL]


def _break_files_type(data: Data) -> None:
    _section(data, "models", VAD_MODEL)["files"] = "silero_vad_op18_ifless.onnx"


def _break_old_default_engine(data: Data) -> None:
    _section(data, "selection")["default_engine"] = "whisper"


def _break_default_config(data: Data) -> None:
    _section(data, "selection")["default_config"] = "auto"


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


def _break_caching_on_an_open_configuration(data: Data) -> None:
    _section(data, "configurations", "whisper")["runtime_layer_caching"] = False


def _break_caching_type(data: Data) -> None:
    _section(data, "configurations", "parakeet-gpu")["runtime_layer_caching"] = "no"


def _break_workers_caching_type(data: Data) -> None:
    _section(data, "workers")["runtime_layer_caching"] = 1


def _break_missing_workers_caching(data: Data) -> None:
    del _section(data, "workers")["runtime_layer_caching"]


def _break_no_worker_configuration(data: Data) -> None:
    configurations = _section(data, "configurations")
    for config_id in ("whisper-turbo-gpu", "whisper-large-v3-gpu", "parakeet-gpu", "parakeet-npu"):
        del configurations[config_id]


def _break_default_config_with_no_candidate(data: Data) -> None:
    configurations = _section(data, "configurations")
    del configurations["whisper-turbo-gpu"]
    del configurations["whisper-large-v3-gpu"]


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
    _break_model_without_engine,
    _break_missing_traits,
    _break_missing_max_chunk_s,
    _break_traits_type,
    _break_trait_with_a_fixed_label,
    _break_model_reference,
    _break_auto_id,
    _break_default_id,
    _break_no_configurations,
    _break_short_revision,
    _break_missing_vad,
    _break_files_type,
    _break_old_default_engine,
    _break_default_config,
    _break_request_limits,
    _break_memory_reserve,
    _break_missing_max_memory,
    _break_old_max_total_audio,
    _break_parakeet_window,
    _break_caching_on_an_open_configuration,
    _break_caching_type,
    _break_workers_caching_type,
    _break_missing_workers_caching,
    _break_no_worker_configuration,
    _break_default_config_with_no_candidate,
    _break_root_type,
]


@pytest.mark.parametrize("break_data", BREAKS, ids=[item.__name__.removeprefix("_break_") for item in BREAKS])
def test_invalid_config_raises_config_error(break_data: Callable[[Data], None]) -> None:
    data = copy.deepcopy(_default_data())
    break_data(data)
    with pytest.raises(ConfigError):
        parse_config(data)


def test_zero_grace_is_valid() -> None:
    data = copy.deepcopy(_default_data())
    _section(data, "scheduler")["priority_grace_s"] = 0
    config: Config = parse_config(data)
    assert config.scheduler.priority_grace_s == 0


def test_parakeet_window_limits_only_parakeet() -> None:
    data = copy.deepcopy(_default_data())
    _section(data, "models", "parakeet-tdt-0.6b-v3")["max_chunk_s"] = 20
    _section(data, "models", "whisper-large-v3-turbo")["max_chunk_s"] = 40
    config = parse_config(data)
    assert config.models["parakeet-tdt-0.6b-v3"].max_chunk_s == 20
    assert config.models["whisper-large-v3-turbo"].max_chunk_s == 40


def test_configurations_with_open_parts_are_valid() -> None:
    data = copy.deepcopy(_default_data())
    del _section(data, "configurations", "whisper-turbo-gpu")["backend"]
    _section(data, "configurations")["npu"] = {"backend": "NPU"}
    # A model that no configuration uses needs no traits and no max_chunk_s.
    _section(data, "models")["unused"] = {"repo": "a/b", "revision": "0" * 40}
    _section(data, "models", "whisper-large-v3")["traits"] = []
    config = parse_config(data)
    turbo = config.configurations["whisper-turbo-gpu"]
    assert (turbo.backend, turbo.is_worker) == (None, False)
    npu = config.configurations["npu"]
    assert (npu.engine, npu.model, npu.backend, npu.is_worker) == (None, None, "NPU", False)
    assert config.models["whisper-large-v3"].traits == ()


def test_a_worker_configuration_can_replace_runtime_layer_caching() -> None:
    data = copy.deepcopy(_default_data())
    _section(data, "workers")["runtime_layer_caching"] = False
    _section(data, "configurations", "parakeet-npu")["runtime_layer_caching"] = True
    config = parse_config(data)
    values = {item.id: config.workers.caching(item) for item in config.configurations.values() if item.is_worker}
    assert values == {
        "whisper-turbo-gpu": False,
        "whisper-large-v3-gpu": False,
        "parakeet-gpu": False,
        "parakeet-npu": True,
    }
    assert config.configurations["whisper-turbo-gpu"].runtime_layer_caching is None


def test_default_config_can_be_a_worker() -> None:
    data = copy.deepcopy(_default_data())
    _section(data, "selection")["default_config"] = "parakeet-npu"
    assert parse_config(data).selection.default_config == "parakeet-npu"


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
