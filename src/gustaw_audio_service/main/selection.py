"""The selection: the worker and the class of a request (DESIGN, section 6.1.2).

The field model gives the candidates: the workers that match the fixed parts of a
configuration. A chain of filters then keeps one candidate: the language, the preference labels
from left to right, the prompt and the tie.
"""
from __future__ import annotations

import enum
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

from gustaw_audio_service.config import FIXED_LABELS, EngineConfig, ModelSource
from gustaw_audio_service.main.errors import InvalidValueError, ModelNotFoundError
from gustaw_audio_service.main.worker_pool import WorkerPool
from gustaw_audio_service.shared import Capabilities

# The value of the field model that fixes no part of a configuration.
AUTO: str = "auto"
# The value of the field model for the configuration DEFAULT_CONFIG.
DEFAULT: str = "default"
PRIORITY: str = "priority"
BACKGROUND: str = "background"
LANGUAGE_DETECTION: str = "language_detection"
GPU: str = "GPU"
NPU: str = "NPU"
CPU: str = "CPU"
# The slots of the chunk scheduler, in the order that the scheduler fills them.
BACKEND_ORDER: tuple[str, ...] = (GPU, NPU)
# The backends from the fastest to the slowest. No engine runs on the CPU.
BACKEND_SPEED_ORDER: tuple[str, ...] = (GPU, NPU, CPU)


class RequestClass(enum.Enum):
    """The class of a request. The first of the labels priority and background gives it."""

    PRIORITY = "priority"
    NORMAL = "normal"
    BACKGROUND = "background"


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


@dataclass(frozen=True)
class Selection:
    """The result of the selection.

    model_id is the value of the field model. worker is the worker of each chunk of the request.
    max_chunk_s is the maximum chunk length of the model of the worker.
    """

    model_id: str
    worker: Worker
    request_class: RequestClass

    @property
    def configuration_id(self) -> str:
        return self.worker.configuration_id

    @property
    def backend(self) -> str:
        return self.worker.backend

    @property
    def max_chunk_s(self) -> float:
        return self.worker.max_chunk_s


def _speed(worker: Worker) -> int:
    """Return the position of the backend of the worker in BACKEND_SPEED_ORDER: 0 is the fastest."""
    if worker.backend in BACKEND_SPEED_ORDER:
        return BACKEND_SPEED_ORDER.index(worker.backend)
    return len(BACKEND_SPEED_ORDER)


@dataclass(frozen=True)
class Catalog:
    """The configurations, the workers in the order of the configuration file, DEFAULT_CONFIG and the known labels."""

    configurations: Mapping[str, EngineConfig]
    workers: tuple[Worker, ...]
    default_config: str
    labels: frozenset[str]

    @classmethod
    def build(
        cls,
        configurations: Mapping[str, EngineConfig],
        models: Mapping[str, ModelSource],
        default_config: str,
        pool: WorkerPool,
    ) -> Catalog:
        """Make the catalog.

        Raise ValueError for a worker configuration with no worker in the pool, for a model
        of a worker with no traits or no max_chunk_s, and if auto or default_config has no candidate.
        """
        known = set(pool.configuration_ids)
        workers: list[Worker] = []
        for item in configurations.values():
            # A configuration with an open part has no worker.
            if item.engine is None or item.model is None or item.backend is None:
                continue
            if item.id not in known:
                raise ValueError(f"the worker pool has no worker for the configuration {item.id!r}")
            model = models[item.model]
            if model.traits is None or model.max_chunk_s is None:
                raise ValueError(f"the model {item.model!r} has no traits or no max_chunk_s")
            workers.append(
                Worker(
                    configuration_id=item.id,
                    engine=item.engine,
                    model=item.model,
                    backend=item.backend,
                    traits=model.traits,
                    max_chunk_s=model.max_chunk_s,
                    capabilities=pool.capabilities(item.id),
                    languages=pool.languages(item.id),
                )
            )
        traits = {trait for model in models.values() for trait in (model.traits or ())}
        catalog = cls(configurations, tuple(workers), default_config, frozenset(FIXED_LABELS | traits))
        # The model list never shows auto or default with no candidate.
        for model_id in (AUTO, DEFAULT):
            if not catalog.candidates(model_id):
                raise ValueError(f"the model {model_id!r} has no candidate worker")
        return catalog

    def configuration(self, model_id: str) -> EngineConfig | None:
        """Return the configuration of the value of model: None for auto, else ModelNotFoundError if it is unknown."""
        if not model_id:
            raise InvalidValueError("the field model is missing", "model")
        if model_id == AUTO:
            return None
        item = self.configurations.get(self.default_config if model_id == DEFAULT else model_id)
        if item is None:
            raise ModelNotFoundError(model_id)
        return item

    def candidates(self, model_id: str) -> tuple[Worker, ...]:
        """Return the workers that match the fixed parts of the configuration of model, in the order of the file.

        Raise InvalidValueError for an empty model and ModelNotFoundError for an unknown model.
        """
        item = self.configuration(model_id)
        if item is None:
            return self.workers
        return tuple(
            worker
            for worker in self.workers
            if item.engine in (None, worker.engine)
            and item.model in (None, worker.model)
            and item.backend in (None, worker.backend)
        )

    def check_model(self, model_id: str) -> tuple[Worker, ...]:
        """Return the candidates of model. They are never empty.

        Raise InvalidValueError for an empty model, and ModelNotFoundError for an unknown model
        and for a configuration with no candidate. These errors come before the errors of the labels.
        """
        candidates = self.candidates(model_id)
        if not candidates:
            raise ModelNotFoundError(model_id)
        return candidates


def parse_preferences(value: str | None, known: Collection[str]) -> tuple[str, ...]:
    """Return the labels of the form field preferences, in their order.

    The labels are separated by commas. The white space around a label has no effect. No value
    and an empty value give no labels. Raise InvalidValueError for an empty or unknown label.
    """
    if value is None or not value.strip():
        return ()
    labels = tuple(item.strip() for item in value.split(","))
    check_labels(labels, known)
    return labels


def check_labels(labels: Sequence[str], known: Collection[str]) -> None:
    """Raise InvalidValueError for a label that is not a known label."""
    for label in labels:
        if label not in known:
            raise InvalidValueError(f"the preference label {label!r} is not known", "preferences")


def request_class(labels: Sequence[str]) -> RequestClass:
    """Return the class of the labels: the first of priority and background, else normal."""
    for label in labels:
        if label == PRIORITY:
            return RequestClass.PRIORITY
        if label == BACKGROUND:
            return RequestClass.BACKGROUND
    return RequestClass.NORMAL


def _label_filter(label: str) -> Callable[[Sequence[Worker]], list[Worker]]:
    """Return the filter of a known label."""

    def by_speed(fastest: bool) -> Callable[[Sequence[Worker]], list[Worker]]:
        def keep(candidates: Sequence[Worker]) -> list[Worker]:
            speeds = [_speed(worker) for worker in candidates]
            if not speeds:
                return []
            wanted = min(speeds) if fastest else max(speeds)
            return [worker for worker in candidates if _speed(worker) == wanted]

        return keep

    if label == PRIORITY:
        return by_speed(True)
    if label == BACKGROUND:
        return by_speed(False)
    if label == LANGUAGE_DETECTION:
        return lambda candidates: [worker for worker in candidates if worker.capabilities.language_detection]
    return lambda candidates: [worker for worker in candidates if label in worker.traits]


def _tie(candidates: Sequence[Worker]) -> Worker:
    """Return the candidate with the most capabilities, then the fastest backend, then the first in the list."""
    return min(
        enumerate(candidates),
        key=lambda item: (-len(item[1].capabilities.names()), _speed(item[1]), item[0]),
    )[1]


def select(
    catalog: Catalog,
    model_id: str,
    labels: Sequence[str],
    language: str | None = None,
    prompt: str | None = None,
) -> Selection:
    """Return the selection of a request (DESIGN, section 6.1.2).

    The errors come in this order: the errors of model (Catalog.check_model), an unknown label
    (InvalidValueError), a language that no candidate knows (InvalidValueError).
    """
    candidates = list(catalog.check_model(model_id))
    check_labels(labels, catalog.labels)
    # The filter language is never skipped.
    if language is not None:
        candidates = [worker for worker in candidates if worker.languages is None or language in worker.languages]
        if not candidates:
            raise InvalidValueError(f"no worker of the model {model_id!r} knows the language {language!r}", "language")
    # A filter whose output is empty is skipped.
    for label in labels:
        candidates = _label_filter(label)(candidates) or candidates
    if prompt:
        candidates = [worker for worker in candidates if worker.capabilities.prompt] or candidates
    return Selection(model_id=model_id, worker=_tie(candidates), request_class=request_class(labels))
