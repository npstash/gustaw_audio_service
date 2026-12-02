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
QUALITIES: frozenset[str] = frozenset({"fast", "accurate"})
PREFERENCE_LABELS: frozenset[str] = frozenset({"performance", "quality", "background"})
# The key in "models" of the voice activity detector.
VAD_MODEL: str = "silero-vad"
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
    """A model on Hugging Face at one commit."""

    name: str
    repo: str
    revision: str
    files: tuple[str, ...] | None


@dataclass(frozen=True)
class EngineConfig:
    """One engine with one model, and optionally one backend."""

    id: str
    engine: str
    model: str
    backend: str | None
    quality: str
    max_chunk_s: float


@dataclass(frozen=True)
class WorkersConfig:
    chunk_timeout_s: float


@dataclass(frozen=True)
class SelectionConfig:
    default_engine: str
    default_preferences: tuple[str, ...]


@dataclass(frozen=True)
class RequestsConfig:
    limit: int
    non_performance_limit: int
    retry_after_s: int


@dataclass(frozen=True)
class SchedulerConfig:
    performance_preference_request_grace_s: float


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

    def strings(self, key: str, allowed: frozenset[str] | None = None) -> tuple[str, ...]:
        value = self._get(key)
        if not isinstance(value, list) or not value:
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
    section.close()
    return ModelSource(name=name, repo=repo, revision=revision, files=files)


def _configuration(config_id: str, section: _Section) -> EngineConfig:
    engine = section.string("engine", ENGINES)
    backend = section.string("backend", BACKENDS) if section.has("backend") else None
    if backend is not None and backend not in ENGINE_BACKENDS[engine]:
        raise ConfigError(f"configurations.{config_id}.backend: {engine} cannot run on {backend}")
    result = EngineConfig(
        id=config_id,
        engine=engine,
        model=section.string("model"),
        backend=backend,
        quality=section.string("quality", QUALITIES),
        max_chunk_s=section.number("max_chunk_s"),
    )
    section.close()
    # The parakeet encoder has a static input of PARAKEET_WINDOW_S. A longer chunk cannot run.
    if engine == "parakeet" and result.max_chunk_s > PARAKEET_WINDOW_S:
        raise ConfigError(
            f"configurations.{config_id}.max_chunk_s: {result.max_chunk_s:g} is more than the "
            f"parakeet window of {PARAKEET_WINDOW_S:g} s"
        )
    return result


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
        if item.model not in models:
            raise ConfigError(f"configurations.{item.id}.model: {item.model!r} is not a key of models")
        if item.id == "auto":
            raise ConfigError("configurations.auto: the ID auto is reserved")

    workers_section = root.section("workers")
    workers = WorkersConfig(chunk_timeout_s=workers_section.number("chunk_timeout_s"))
    workers_section.close()

    selection_section = root.section("selection")
    selection = SelectionConfig(
        default_engine=selection_section.string("default_engine", ENGINES),
        default_preferences=selection_section.strings("default_preferences", PREFERENCE_LABELS),
    )
    selection_section.close()
    if not any(item.engine == selection.default_engine for item in configurations.values()):
        raise ConfigError(
            f"selection.default_engine: no configuration has the engine {selection.default_engine!r}"
        )

    requests_section = root.section("requests")
    requests = RequestsConfig(
        limit=requests_section.integer("limit"),
        non_performance_limit=requests_section.integer("non_performance_limit"),
        retry_after_s=requests_section.integer("retry_after_s"),
    )
    requests_section.close()
    if requests.non_performance_limit > requests.limit:
        raise ConfigError("requests.non_performance_limit: must not be more than requests.limit")

    scheduler_section = root.section("scheduler")
    scheduler = SchedulerConfig(
        performance_preference_request_grace_s=scheduler_section.number(
            "performance_preference_request_grace_s", allow_zero=True
        ),
    )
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
