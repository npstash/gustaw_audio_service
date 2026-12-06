"""The selection: the configuration and the class of a request (DESIGN, section 6.1.2).

The field model gives the configuration: its ID or an alias. Each worker of the configuration
must know the language of the request. The field priority gives the class.
"""
from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass

from gustaw_audio_service.config import NO_HALLUCINATION, CombinedConfig, ConfigItem, EngineConfig, ModelSource
from gustaw_audio_service.main.errors import InvalidValueError, ModelNotFoundError
from gustaw_audio_service.main.worker_pool import WorkerPool
from gustaw_audio_service.shared import Capabilities

GPU: str = "GPU"
NPU: str = "NPU"
# The slots of the chunk scheduler, in the order that the scheduler fills them.
BACKEND_ORDER: tuple[str, ...] = (GPU, NPU)


class RequestClass(enum.Enum):
    """The class of a request. The field priority gives it."""

    PRIORITY = "priority"
    NORMAL = "normal"


@dataclass(frozen=True)
class Worker:
    """A worker configuration with the values of its model and of the worker pool.

    languages is None if the model accepts each language.
    """

    configuration_id: str
    engine: str
    model: str
    backend: str
    # The traits of the model, in the order of the configuration file.
    traits: tuple[str, ...]
    max_chunk_s: float
    capabilities: Capabilities
    languages: frozenset[str] | None

    @property
    def no_hallucination(self) -> bool:
        """Return True if the model has the trait NO_HALLUCINATION."""
        return NO_HALLUCINATION in self.traits

    def knows(self, language: str) -> bool:
        """Return True if the model accepts the language."""
        return self.languages is None or language in self.languages


@dataclass(frozen=True)
class Configuration:
    """A configuration of the catalog: one worker, or a primary and a guard worker.

    guard is None for a worker configuration.
    """

    id: str
    primary: Worker
    guard: Worker | None = None

    @property
    def workers(self) -> tuple[Worker, ...]:
        """Return the primary, then the guard if the configuration has one."""
        return (self.primary,) if self.guard is None else (self.primary, self.guard)

    @property
    def max_chunk_s(self) -> float:
        """Return the smallest maximum chunk length of the models of the workers."""
        return min(worker.max_chunk_s for worker in self.workers)


@dataclass(frozen=True)
class Selection:
    """The result of the selection.

    model_id is the value of the field model. The chunks of the request run on the primary, and
    also on the guard if it is not None.
    """

    model_id: str
    configuration_id: str
    primary: Worker
    guard: Worker | None
    request_class: RequestClass

    @property
    def workers(self) -> tuple[Worker, ...]:
        """Return the primary, then the guard if the selection has one."""
        return (self.primary,) if self.guard is None else (self.primary, self.guard)

    @property
    def backends(self) -> tuple[str, ...]:
        """Return the backends of the workers: the slots of each chunk of the request."""
        return tuple(worker.backend for worker in self.workers)

    @property
    def max_chunk_s(self) -> float:
        """Return the smallest maximum chunk length of the models of the workers."""
        return min(worker.max_chunk_s for worker in self.workers)


def _worker(item: EngineConfig, models: Mapping[str, ModelSource], pool: WorkerPool) -> Worker:
    """Return the worker of the worker configuration. Raise ValueError if it is not valid."""
    if item.id not in pool.configuration_ids:
        raise ValueError(f"the worker pool has no worker for the configuration {item.id!r}")
    model = models.get(item.model)
    if model is None or model.max_chunk_s is None:
        raise ValueError(f"the model {item.model!r} is not known or has no max_chunk_s")
    return Worker(
        configuration_id=item.id,
        engine=item.engine,
        model=item.model,
        backend=item.backend,
        traits=model.traits,
        max_chunk_s=model.max_chunk_s,
        capabilities=pool.capabilities(item.id),
        languages=pool.languages(item.id),
    )


def _combined(item: CombinedConfig, workers: Mapping[str, Worker]) -> Configuration:
    """Return the combined configuration: the guard is the worker whose model has the trait NO_HALLUCINATION."""
    named = [workers.get(worker_id) for worker_id in item.combine]
    found = [worker for worker in named if worker is not None]
    if len(found) != 2:
        raise ValueError(f"the combined configuration {item.id!r} does not name two worker configurations")
    guards = [worker for worker in found if worker.no_hallucination]
    others = [worker for worker in found if not worker.no_hallucination]
    if len(guards) != 1 or len(others) != 1:
        raise ValueError(
            f"the combined configuration {item.id!r} needs exactly one worker with the trait {NO_HALLUCINATION}"
        )
    return Configuration(item.id, primary=others[0], guard=guards[0])


@dataclass(frozen=True)
class Catalog:
    """The configurations in the order of the configuration file, and the aliases."""

    configurations: Mapping[str, Configuration]
    aliases: Mapping[str, str]

    @classmethod
    def build(
        cls,
        configurations: Mapping[str, ConfigItem],
        models: Mapping[str, ModelSource],
        aliases: Mapping[str, str],
        pool: WorkerPool,
    ) -> Catalog:
        """Make the catalog.

        Raise ValueError for a worker configuration with no worker in the pool, for a model of a
        configuration with no max_chunk_s, for a combined configuration that does not have
        exactly one worker with the trait NO_HALLUCINATION, and for an alias of an unknown configuration.
        """
        workers = {
            item.id: _worker(item, models, pool) for item in configurations.values() if isinstance(item, EngineConfig)
        }
        items: dict[str, Configuration] = {}
        for item in configurations.values():
            if isinstance(item, CombinedConfig):
                items[item.id] = _combined(item, workers)
            else:
                items[item.id] = Configuration(item.id, workers[item.id])
        for alias, target in aliases.items():
            if target not in items:
                raise ValueError(f"the alias {alias!r} names the unknown configuration {target!r}")
        return cls(items, dict(aliases))

    def configuration(self, model_id: str) -> Configuration:
        """Return the configuration of the value of model: its ID or an alias.

        Raise InvalidValueError for an empty value and ModelNotFoundError for an unknown value.
        """
        if not model_id:
            raise InvalidValueError("the field model is missing", "model")
        item = self.configurations.get(self.aliases.get(model_id, model_id))
        if item is None:
            raise ModelNotFoundError(model_id)
        return item


def select(catalog: Catalog, model_id: str, language: str | None = None, priority: bool = True) -> Selection:
    """Return the selection of a request (DESIGN, section 6.1.2).

    The errors come in this order: the errors of model (Catalog.configuration), then a language
    that a worker of the configuration does not know (InvalidValueError).
    """
    item = catalog.configuration(model_id)
    if language is not None:
        for worker in item.workers:
            if not worker.knows(language):
                raise InvalidValueError(
                    f"the worker {worker.configuration_id!r} of the model {model_id!r} does not know the language {language!r}",
                    "language",
                )
    return Selection(
        model_id=model_id,
        configuration_id=item.id,
        primary=item.primary,
        guard=item.guard,
        request_class=RequestClass.PRIORITY if priority else RequestClass.NORMAL,
    )
