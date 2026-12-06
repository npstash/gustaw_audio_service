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

from gustaw_audio_service.shared import BACKENDS
from gustaw_audio_service.worker.engine import EngineProvider
from gustaw_audio_service.worker.registry import ProviderError, load_provider

PROJECT_DIR: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_DIR / "config" / "config.yaml"
# The configuration folder of the service below the configuration folder of the user, and the file in it.
CONFIG_FOLDER: str = "gustaw_audio_service"
CONFIG_FILE: str = "config.yaml"

# DEFAULT_ALIAS: the alias that the configuration file must have.
DEFAULT_ALIAS: str = "default"
# NO_HALLUCINATION: the trait of a model that writes no text in silence and no repetitions. The code reads it.
NO_HALLUCINATION: str = "no_hallucination"
# The bytes of one MB of the configuration file.
BYTES_PER_MB: int = 1024 * 1024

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

    traits is empty for a model with no such key. max_chunk_s is None for a model with no such
    key. A model that a configuration uses has max_chunk_s.
    """

    name: str
    repo: str
    revision: str
    files: tuple[str, ...] | None
    traits: tuple[str, ...] = ()
    max_chunk_s: float | None = None


@dataclass(frozen=True)
class EngineSource:
    """An engine: its name in the configuration file and the class of its engine provider."""

    name: str
    provider: type[EngineProvider]


@dataclass(frozen=True)
class EngineConfig:
    """A worker configuration: the engine, the model and the backend of one worker process.

    runtime_layer_caching is the value of the key of the configuration, or None without the
    key. None uses workers.runtime_layer_caching.
    """

    id: str
    engine: str
    model: str
    backend: str
    runtime_layer_caching: bool | None = None


@dataclass(frozen=True)
class CombinedConfig:
    """A combined configuration: two worker configurations on different backends.

    combine holds the IDs of the two worker configurations, in the order of the file. The worker
    whose model has the trait NO_HALLUCINATION is the guard; the other one is the primary.
    """

    id: str
    combine: tuple[str, str]


# A configuration of the file: a worker configuration or a combined configuration.
type ConfigItem = EngineConfig | CombinedConfig


@dataclass(frozen=True)
class WorkersConfig:
    chunk_timeout_s: float
    # RUNTIME_LAYER_CACHING: the OpenVINO model cache (CACHE_DIR) of a worker with no own value.
    runtime_layer_caching: bool

    def caching(self, item: EngineConfig) -> bool:
        """Return the value of RUNTIME_LAYER_CACHING of the worker configuration item."""
        return self.runtime_layer_caching if item.runtime_layer_caching is None else item.runtime_layer_caching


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
    # VAD_MODEL: the key in models of the voice activity detector.
    vad_model: str


@dataclass(frozen=True)
class MergeConfig:
    min_match_words: int


@dataclass(frozen=True)
class PreprocessConfig:
    # PREPROCESS_MARGIN: the audio before and after each speech part.
    margin_s: float


@dataclass(frozen=True)
class RepetitionConfig:
    # REPEAT_WORDS: the number of words of a phrase. REPEAT_MAX: the number of occurrences above which it is a repetition.
    words: int
    max: int


@dataclass(frozen=True)
class CombineConfig:
    # GUARD_GAP: the minimum time with no guard word in which the primary words are removed.
    guard_gap_s: float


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
    # Each engine name with its engine provider, in the order of the file.
    engines: Mapping[str, EngineSource]
    configurations: Mapping[str, ConfigItem]
    # Each alias with the ID of its configuration, in the order of the file.
    aliases: Mapping[str, str]
    models: Mapping[str, ModelSource]
    workers: WorkersConfig
    requests: RequestsConfig
    scheduler: SchedulerConfig
    decode: DecodeConfig
    split: SplitConfig
    merge: MergeConfig
    preprocess: PreprocessConfig
    repetition: RepetitionConfig
    combine: CombineConfig
    jobs: JobsConfig
    speakers: SpeakersConfig
    persona_db: PersonaDbConfig

    @property
    def worker_configurations(self) -> Mapping[str, EngineConfig]:
        """Return the worker configurations in the order of the file."""
        return {key: item for key, item in self.configurations.items() if isinstance(item, EngineConfig)}

    @property
    def combined_configurations(self) -> Mapping[str, CombinedConfig]:
        """Return the combined configurations in the order of the file."""
        return {key: item for key, item in self.configurations.items() if isinstance(item, CombinedConfig)}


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
    traits = section.strings("traits", allow_empty=True) if section.has("traits") else ()
    max_chunk_s = section.number("max_chunk_s") if section.has("max_chunk_s") else None
    section.close()
    return ModelSource(name=name, repo=repo, revision=revision, files=files, traits=traits, max_chunk_s=max_chunk_s)


def _engine(name: str, section: _Section) -> EngineSource:
    reference = section.string("provider")
    section.close()
    try:
        provider = load_provider(reference)
    except ProviderError as error:
        raise ConfigError(f"engines.{name}.provider: {error}") from error
    return EngineSource(name=name, provider=provider)


def _configuration(config_id: str, section: _Section, engines: Mapping[str, EngineSource]) -> ConfigItem:
    if section.has("combine"):
        return _combined(config_id, section)
    engine = section.string("engine", frozenset(engines))
    model = section.string("model")
    backend = section.string("backend", frozenset(BACKENDS))
    caching = section.boolean("runtime_layer_caching") if section.has("runtime_layer_caching") else None
    section.close()
    if backend not in engines[engine].provider.backends():
        raise ConfigError(f"configurations.{config_id}.backend: the engine {engine} cannot run on {backend}")
    return EngineConfig(id=config_id, engine=engine, model=model, backend=backend, runtime_layer_caching=caching)


def _combined(config_id: str, section: _Section) -> CombinedConfig:
    if section.has("runtime_layer_caching"):
        raise ConfigError(
            f"configurations.{config_id}.runtime_layer_caching: a combined configuration cannot have this key"
        )
    ids = section.strings("combine")
    section.close()
    if len(ids) != 2:
        raise ConfigError(f"configurations.{config_id}.combine: expected two IDs of worker configurations")
    return CombinedConfig(id=config_id, combine=(ids[0], ids[1]))


def _check_combined(
    item: CombinedConfig, configurations: Mapping[str, ConfigItem], models: Mapping[str, ModelSource]
) -> None:
    """Raise ConfigError if the combined configuration does not name two workers as DESIGN, section 8.2, asks."""
    key = f"configurations.{item.id}.combine"
    workers: list[EngineConfig] = []
    for worker_id in item.combine:
        worker = configurations.get(worker_id)
        if not isinstance(worker, EngineConfig):
            raise ConfigError(f"{key}: {worker_id!r} is not an ID of a worker configuration")
        workers.append(worker)
    if workers[0].backend == workers[1].backend:
        raise ConfigError(f"{key}: the two worker configurations must be on different backends")
    guards = [worker for worker in workers if NO_HALLUCINATION in models[worker.model].traits]
    if len(guards) != 1:
        raise ConfigError(f"{key}: exactly one of the two models must have the trait {NO_HALLUCINATION}")


def _check_model(item: EngineConfig, models: Mapping[str, ModelSource], engines: Mapping[str, EngineSource]) -> None:
    """Raise ConfigError if the model of the configuration is not valid for it."""
    model = models.get(item.model)
    if model is None:
        raise ConfigError(f"configurations.{item.id}.model: {item.model!r} is not a key of models")
    if model.max_chunk_s is None:
        raise ConfigError(f"models.{item.model}: a model of a configuration needs max_chunk_s")
    # The engine provider can limit the chunk length, e.g. by a static input of its model.
    limit = engines[item.engine].provider.chunk_limit_s()
    if limit is not None and model.max_chunk_s > limit:
        raise ConfigError(
            f"models.{item.model}.max_chunk_s: {model.max_chunk_s:g} is more than the "
            f"chunk limit of {limit:g} s of the engine {item.engine}"
        )


def _check_aliases(aliases: Mapping[str, str], configurations: Mapping[str, object]) -> None:
    """Raise ConfigError for an alias with the ID of a configuration, of an unknown configuration, or no DEFAULT_ALIAS."""
    for alias, target in aliases.items():
        if alias in configurations:
            raise ConfigError(f"aliases.{alias}: the alias has the ID of a configuration")
        if target not in configurations:
            raise ConfigError(f"aliases.{alias}: {target!r} is not an ID of configurations")
    if DEFAULT_ALIAS not in aliases:
        raise ConfigError(f"aliases.{DEFAULT_ALIAS}: missing")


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

    engines_section = root.section("engines")
    engines = {name: _engine(name, engines_section.section(name)) for name in engines_section.keys()}
    engines_section.close()

    configurations_section = root.section("configurations")
    configurations = {
        config_id: _configuration(config_id, configurations_section.section(config_id), engines)
        for config_id in configurations_section.keys()
    }
    configurations_section.close()
    if not configurations:
        raise ConfigError("configurations: expected at least one configuration")
    for item in configurations.values():
        if isinstance(item, EngineConfig):
            _check_model(item, models, engines)
    if not any(isinstance(item, EngineConfig) for item in configurations.values()):
        raise ConfigError("configurations: expected at least one worker configuration")
    for item in configurations.values():
        if isinstance(item, CombinedConfig):
            _check_combined(item, configurations, models)

    aliases_section = root.section("aliases")
    aliases = {alias: aliases_section.string(alias) for alias in aliases_section.keys()}
    aliases_section.close()
    _check_aliases(aliases, configurations)

    workers_section = root.section("workers")
    workers = WorkersConfig(
        chunk_timeout_s=workers_section.number("chunk_timeout_s"),
        runtime_layer_caching=workers_section.boolean("runtime_layer_caching"),
    )
    workers_section.close()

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
        vad_model=split_section.string("vad_model"),
    )
    split_section.close()
    if split.vad_model not in models:
        raise ConfigError(f"split.vad_model: {split.vad_model!r} is not a key of models")

    merge_section = root.section("merge")
    merge = MergeConfig(min_match_words=merge_section.integer("min_match_words"))
    merge_section.close()

    preprocess_section = root.section("preprocess")
    preprocess = PreprocessConfig(margin_s=preprocess_section.number("margin_s", allow_zero=True))
    preprocess_section.close()

    repetition_section = root.section("repetition")
    repetition = RepetitionConfig(words=repetition_section.integer("words"), max=repetition_section.integer("max"))
    repetition_section.close()

    combine_section = root.section("combine")
    combine = CombineConfig(guard_gap_s=combine_section.number("guard_gap_s"))
    combine_section.close()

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
        engines=engines,
        configurations=configurations,
        aliases=aliases,
        models=models,
        workers=workers,
        requests=requests,
        scheduler=scheduler,
        decode=decode,
        split=split,
        merge=merge,
        preprocess=preprocess,
        repetition=repetition,
        combine=combine,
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
