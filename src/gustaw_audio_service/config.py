"""The configuration of the service: select the configuration file, load it and validate it.

The file is the first of these: the --config option, config.yaml in the configuration folder of
the user, config/config.yaml of the project. Each section of the file is a frozen dataclass.
A value that is missing, has the wrong type or is not allowed raises ConfigError. A key that is
not known also raises ConfigError.
"""
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from gustaw_audio_service.shared import PARAKEET_WINDOW_S

PROJECT_DIR: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_DIR / "config" / "config.yaml"
# The configuration folder of the service below the configuration folder of the user, and the file in it.
CONFIG_FOLDER: str = "gustaw_audio_service"
CONFIG_FILE: str = "config.yaml"

ENGINES: frozenset[str] = frozenset({"whisper", "parakeet"})
BACKENDS: frozenset[str] = frozenset({"GPU", "NPU"})
# The configuration IDs that the field model of a request uses for its own values.
RESERVED_IDS: frozenset[str] = frozenset({"auto", "default"})
# The preference labels that are not traits. A trait of a model must not have one of these names.
FIXED_LABELS: frozenset[str] = frozenset({"priority", "background", "language_detection"})
# The key in "models" of the voice activity detector.
VAD_MODEL: str = "silero-vad"
# The bytes of one MB of the configuration file.
BYTES_PER_MB: int = 1024 * 1024
# Each engine can run only on these backends.
ENGINE_BACKENDS: Mapping[str, frozenset[str]] = {
    "whisper": frozenset({"GPU"}),
    "parakeet": frozenset({"GPU", "NPU"}),
}

_COMMIT_ID = re.compile(r"[0-9a-f]{40}")


class ConfigError(Exception):
    """The configuration file is not valid."""


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int


@dataclass(frozen=True)
class ModelSource:
    """A model on Hugging Face at one commit.

    traits and max_chunk_s are None for a model that has no such key. A model that a
    configuration uses has both.
    """

    name: str
    repo: str
    revision: str
    files: tuple[str, ...] | None
    traits: tuple[str, ...] | None = None
    max_chunk_s: float | None = None


@dataclass(frozen=True)
class EngineConfig:
    """A configuration: the fixed parts engine, model and backend. None is an open part.

    runtime_layer_caching is the value of the key of a worker configuration, or None without
    the key. None uses workers.runtime_layer_caching.
    """

    id: str
    engine: str | None
    model: str | None
    backend: str | None
    runtime_layer_caching: bool | None = None

    @property
    def is_worker(self) -> bool:
        """Return True if the configuration fixes each part: it is one worker process."""
        return self.engine is not None and self.model is not None and self.backend is not None

    def matches(self, worker: EngineConfig) -> bool:
        """Return True if the worker configuration has each fixed part of this configuration."""
        return (
            self.engine in (None, worker.engine)
            and self.model in (None, worker.model)
            and self.backend in (None, worker.backend)
        )


@dataclass(frozen=True)
class WorkersConfig:
    chunk_timeout_s: float
    # RUNTIME_LAYER_CACHING: the OpenVINO model cache (CACHE_DIR) of a worker with no own value.
    runtime_layer_caching: bool

    def caching(self, item: EngineConfig) -> bool:
        """Return the value of RUNTIME_LAYER_CACHING of the worker configuration item."""
        return self.runtime_layer_caching if item.runtime_layer_caching is None else item.runtime_layer_caching


@dataclass(frozen=True)
class SelectionConfig:
    default_config: str


@dataclass(frozen=True)
class RequestsConfig:
    limit: int
    non_priority_limit: int
    retry_after_s: int
    # MAX_REQUEST_MEMORY and PRIORITY_MEMORY_RESERVE, in MB of BYTES_PER_MB bytes.
    max_memory_mb: float
    priority_memory_reserve_mb: float

    @property
    def max_memory_bytes(self) -> int:
        """Return MAX_REQUEST_MEMORY in bytes."""
        return int(self.max_memory_mb * BYTES_PER_MB)

    @property
    def priority_reserve_bytes(self) -> int:
        """Return PRIORITY_MEMORY_RESERVE in bytes."""
        return int(self.priority_memory_reserve_mb * BYTES_PER_MB)


@dataclass(frozen=True)
class SchedulerConfig:
    priority_grace_s: float


@dataclass(frozen=True)
class DecodeConfig:
    concurrency: int
    max_upload_mb: float


@dataclass(frozen=True)
class SplitConfig:
    overlap_s: float
    min_silence_s: float
    vad_device: str


@dataclass(frozen=True)
class MergeConfig:
    min_match_words: int


@dataclass(frozen=True)
class JobsConfig:
    result_ttl_s: float


@dataclass(frozen=True)
class SpeakersConfig:
    provider: str
    min_sample_s: float


@dataclass(frozen=True)
class PersonaDbConfig:
    url: str


@dataclass(frozen=True)
class Config:
    server: ServerConfig
    configurations: Mapping[str, EngineConfig]
    models: Mapping[str, ModelSource]
    workers: WorkersConfig
    selection: SelectionConfig
    requests: RequestsConfig
    scheduler: SchedulerConfig
    decode: DecodeConfig
    split: SplitConfig
    merge: MergeConfig
    jobs: JobsConfig
    speakers: SpeakersConfig
    persona_db: PersonaDbConfig


class _Section:
    """Read the values of one mapping of the file. Each read removes the key from the open keys."""

    def __init__(self, path: str, value: object) -> None:
        if not isinstance(value, Mapping):
            raise ConfigError(f"{path}: expected a mapping")
        self._path = path
        self._values: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ConfigError(f"{path}: the key {key!r} is not a string")
            self._values[key] = item
        self._open: set[str] = set(self._values)

    def _key(self, key: str) -> str:
        return f"{self._path}.{key}" if self._path else key

    def _get(self, key: str) -> object:
        if key not in self._values:
            raise ConfigError(f"{self._key(key)}: missing")
        self._open.discard(key)
        return self._values[key]

    def has(self, key: str) -> bool:
        return key in self._values

    def section(self, key: str) -> _Section:
        return _Section(self._key(key), self._get(key))

    def keys(self) -> list[str]:
        return list(self._values)

    def string(self, key: str, allowed: frozenset[str] | None = None) -> str:
        value = self._get(key)
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{self._key(key)}: expected a string that is not empty")
        if allowed is not None and value not in allowed:
            raise ConfigError(f"{self._key(key)}: {value!r} is not one of {sorted(allowed)}")
        return value

    def strings(self, key: str, allowed: frozenset[str] | None = None, allow_empty: bool = False) -> tuple[str, ...]:
        value = self._get(key)
        if not isinstance(value, list) or not (value or allow_empty):
            raise ConfigError(f"{self._key(key)}: expected a list that is not empty")
        result: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item:
                raise ConfigError(f"{self._key(key)}: each item must be a string that is not empty")
            if allowed is not None and item not in allowed:
                raise ConfigError(f"{self._key(key)}: {item!r} is not one of {sorted(allowed)}")
            result.append(item)
        return tuple(result)

    def integer(self, key: str, minimum: int = 1, maximum: int | None = None) -> int:
        value = self._get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{self._key(key)}: expected an integer")
        if value < minimum or (maximum is not None and value > maximum):
            raise ConfigError(f"{self._key(key)}: {value} is out of range")
        return value

    def boolean(self, key: str) -> bool:
        value = self._get(key)
        if not isinstance(value, bool):
            raise ConfigError(f"{self._key(key)}: expected true or false")
        return value

    def number(self, key: str, allow_zero: bool = False) -> float:
        """A number that is more than zero, or zero if allow_zero is true."""
        value = self._get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{self._key(key)}: expected a number")
        if value < 0 or (value == 0 and not allow_zero):
            raise ConfigError(f"{self._key(key)}: {value} is out of range")
        return float(value)

    def close(self) -> None:
        """Raise ConfigError for each key that no read used."""
        if self._open:
            raise ConfigError(f"{self._path or 'config'}: unknown keys {sorted(self._open)}")


def _model(name: str, section: _Section) -> ModelSource:
    repo = section.string("repo")
    revision = section.string("revision")
    if not _COMMIT_ID.fullmatch(revision):
        raise ConfigError(f"models.{name}.revision: expected a full commit ID (40 hex digits)")
    files = section.strings("files") if section.has("files") else None
    traits = section.strings("traits", allow_empty=True) if section.has("traits") else None
    if traits is not None:
        for trait in traits:
            if trait in FIXED_LABELS:
                raise ConfigError(f"models.{name}.traits: {trait!r} is a fixed preference label")
    max_chunk_s = section.number("max_chunk_s") if section.has("max_chunk_s") else None
    section.close()
    return ModelSource(name=name, repo=repo, revision=revision, files=files, traits=traits, max_chunk_s=max_chunk_s)


def _configuration(config_id: str, section: _Section) -> EngineConfig:
    engine = section.string("engine", ENGINES) if section.has("engine") else None
    model = section.string("model") if section.has("model") else None
    backend = section.string("backend", BACKENDS) if section.has("backend") else None
    caching = section.boolean("runtime_layer_caching") if section.has("runtime_layer_caching") else None
    section.close()
    if model is not None and engine is None:
        raise ConfigError(f"configurations.{config_id}.model: a model needs an engine")
    if engine is not None and backend is not None and backend not in ENGINE_BACKENDS[engine]:
        raise ConfigError(f"configurations.{config_id}.backend: {engine} cannot run on {backend}")
    item = EngineConfig(id=config_id, engine=engine, model=model, backend=backend, runtime_layer_caching=caching)
    if caching is not None and not item.is_worker:
        raise ConfigError(
            f"configurations.{config_id}.runtime_layer_caching: only a configuration that fixes "
            "the engine, the model and the backend can have this key"
        )
    return item


def _check_model(item: EngineConfig, models: Mapping[str, ModelSource]) -> None:
    """Raise ConfigError if the model of the configuration is not valid for it."""
    if item.model is None:
        return
    model = models.get(item.model)
    if model is None:
        raise ConfigError(f"configurations.{item.id}.model: {item.model!r} is not a key of models")
    if model.traits is None or model.max_chunk_s is None:
        raise ConfigError(f"models.{item.model}: a model of a configuration needs traits and max_chunk_s")
    # The parakeet encoder has a static input of PARAKEET_WINDOW_S. A longer chunk cannot run.
    if item.engine == "parakeet" and model.max_chunk_s > PARAKEET_WINDOW_S:
        raise ConfigError(
            f"models.{item.model}.max_chunk_s: {model.max_chunk_s:g} is more than the "
            f"parakeet window of {PARAKEET_WINDOW_S:g} s"
        )


def parse_config(data: object) -> Config:
    """Make a Config from the parsed content of the file."""
    root = _Section("", data)

    server_section = root.section("server")
    server = ServerConfig(
        host=server_section.string("host"),
        port=server_section.integer("port", 1, 65535),
    )
    server_section.close()

    models_section = root.section("models")
    models = {name: _model(name, models_section.section(name)) for name in models_section.keys()}
    models_section.close()
    if VAD_MODEL not in models:
        raise ConfigError(f"models.{VAD_MODEL}: missing (the voice activity detector)")

    configurations_section = root.section("configurations")
    configurations = {
        config_id: _configuration(config_id, configurations_section.section(config_id))
        for config_id in configurations_section.keys()
    }
    configurations_section.close()
    if not configurations:
        raise ConfigError("configurations: expected at least one configuration")
    for item in configurations.values():
        if item.id in RESERVED_IDS:
            raise ConfigError(f"configurations.{item.id}: the ID {item.id} is reserved")
        _check_model(item, models)
    # auto has each worker as a candidate: it needs at least one worker.
    workers_of_file = [item for item in configurations.values() if item.is_worker]
    if not workers_of_file:
        raise ConfigError("configurations: expected at least one configuration that fixes the engine, the model and the backend")

    workers_section = root.section("workers")
    workers = WorkersConfig(
        chunk_timeout_s=workers_section.number("chunk_timeout_s"),
        runtime_layer_caching=workers_section.boolean("runtime_layer_caching"),
    )
    workers_section.close()

    selection_section = root.section("selection")
    selection = SelectionConfig(default_config=selection_section.string("default_config"))
    selection_section.close()
    default = configurations.get(selection.default_config)
    if default is None:
        raise ConfigError(f"selection.default_config: {selection.default_config!r} is not an ID of configurations")
    if not any(default.matches(worker) for worker in workers_of_file):
        raise ConfigError(f"selection.default_config: the configuration {default.id!r} has no candidate worker")

    requests_section = root.section("requests")
    requests = RequestsConfig(
        limit=requests_section.integer("limit"),
        non_priority_limit=requests_section.integer("non_priority_limit"),
        retry_after_s=requests_section.integer("retry_after_s"),
        max_memory_mb=requests_section.number("max_memory_mb"),
        priority_memory_reserve_mb=requests_section.number("priority_memory_reserve_mb", allow_zero=True),
    )
    requests_section.close()
    if requests.non_priority_limit > requests.limit:
        raise ConfigError("requests.non_priority_limit: must not be more than requests.limit")
    if requests.priority_reserve_bytes >= requests.max_memory_bytes:
        raise ConfigError("requests.priority_memory_reserve_mb: must be less than requests.max_memory_mb")

    scheduler_section = root.section("scheduler")
    scheduler = SchedulerConfig(priority_grace_s=scheduler_section.number("priority_grace_s", allow_zero=True))
    scheduler_section.close()

    decode_section = root.section("decode")
    decode = DecodeConfig(
        concurrency=decode_section.integer("concurrency"),
        max_upload_mb=decode_section.number("max_upload_mb"),
    )
    decode_section.close()

    split_section = root.section("split")
    split = SplitConfig(
        overlap_s=split_section.number("overlap_s"),
        min_silence_s=split_section.number("min_silence_s"),
        vad_device=split_section.string("vad_device"),
    )
    split_section.close()

    merge_section = root.section("merge")
    merge = MergeConfig(min_match_words=merge_section.integer("min_match_words"))
    merge_section.close()

    jobs_section = root.section("jobs")
    jobs = JobsConfig(result_ttl_s=jobs_section.number("result_ttl_s"))
    jobs_section.close()

    speakers_section = root.section("speakers")
    speakers = SpeakersConfig(
        provider=speakers_section.string("provider"),
        min_sample_s=speakers_section.number("min_sample_s"),
    )
    speakers_section.close()

    persona_section = root.section("persona_db")
    persona_db = PersonaDbConfig(url=persona_section.string("url"))
    persona_section.close()

    root.close()
    return Config(
        server=server,
        configurations=configurations,
        models=models,
        workers=workers,
        selection=selection,
        requests=requests,
        scheduler=scheduler,
        decode=decode,
        split=split,
        merge=merge,
        jobs=jobs,
        speakers=speakers,
        persona_db=persona_db,
    )


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    """Read and validate the configuration file."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"{path}: cannot read the file: {error}") from error
    try:
        data: object = YAML(typ="safe").load(text)
    except YAMLError as error:
        raise ConfigError(f"{path}: not valid YAML: {error}") from error
    return parse_config(data)


def user_config_path(environ: Mapping[str, str] = os.environ) -> Path | None:
    """Return the path of config.yaml in the configuration folder of the user.

    The configuration folder is XDG_CONFIG_HOME, else HOME/.config. Each one must be an absolute
    path. Return None if no absolute path is set.
    """
    base = environ.get("XDG_CONFIG_HOME", "")
    if base and Path(base).is_absolute():
        return Path(base) / CONFIG_FOLDER / CONFIG_FILE
    home = environ.get("HOME", "")
    if home and Path(home).is_absolute():
        return Path(home) / ".config" / CONFIG_FOLDER / CONFIG_FILE
    return None


def select_config_path(explicit: Path | None, environ: Mapping[str, str] = os.environ) -> Path:
    """Return the configuration file of the service.

    The explicit path wins. Else the file of user_config_path, if it exists. Else DEFAULT_CONFIG_PATH.
    The selected file replaces the default file: the service does not merge the two files.
    """
    if explicit is not None:
        return explicit
    user = user_config_path(environ)
    if user is not None and user.is_file():
        return user
    return DEFAULT_CONFIG_PATH
