"""The selection: the configuration, the backends and the class of a request (DESIGN, section 6.1.2).

The input is the form field `model` and the ordered preference labels. The output gives each
backend that the request can use, with the configuration of the worker on that backend.
"""
from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from gustaw_audio_service.config import PREFERENCE_LABELS, EngineConfig, SelectionConfig
from gustaw_audio_service.main.errors import InvalidValueError, ModelNotFoundError

# The value of the field model that lets the service select the configuration.
AUTO: str = "auto"
PERFORMANCE: str = "performance"
QUALITY: str = "quality"
BACKGROUND: str = "background"
GPU: str = "GPU"
NPU: str = "NPU"
# The slots of the chunk scheduler, in the order that the scheduler fills them.
BACKEND_ORDER: tuple[str, ...] = (GPU, NPU)
FAST: str = "fast"
ACCURATE: str = "accurate"


class RequestClass(enum.Enum):
    """The class of a request. The speed label gives it."""

    PERFORMANCE = "performance"
    NORMAL = "normal"
    BACKGROUND = "background"


@dataclass(frozen=True)
class Selection:
    """The result of the selection.

    model_id is the value of the field model. engine and model are the engine and the model key
    of the selected configuration. workers maps each backend that the request can use to the
    configuration ID of its worker, in the order of BACKEND_ORDER. max_chunk_s is the maximum
    chunk length of these configurations.
    """

    model_id: str
    engine: str
    model: str
    request_class: RequestClass
    workers: Mapping[str, str]
    max_chunk_s: float


def parse_preferences(value: str | None) -> tuple[str, ...]:
    """Return the labels of the form field preferences, in their order.

    The labels are separated by commas. The white space around a label has no effect. No value
    and an empty value give no labels. Raise InvalidValueError for an empty or unknown label.
    """
    if value is None or not value.strip():
        return ()
    labels = tuple(item.strip() for item in value.split(","))
    check_labels(labels)
    return labels


def check_labels(labels: Sequence[str]) -> None:
    """Raise InvalidValueError for a label that is not a preference label."""
    for label in labels:
        if label not in PREFERENCE_LABELS:
            raise InvalidValueError(f"the preference label {label!r} is not known", "preferences")


def request_class(labels: Sequence[str]) -> RequestClass:
    """Return the class of the labels. The label performance at any place gives a performance request."""
    if PERFORMANCE in labels:
        return RequestClass.PERFORMANCE
    if BACKGROUND in labels:
        return RequestClass.BACKGROUND
    return RequestClass.NORMAL


def wants_accurate(labels: Sequence[str]) -> bool:
    """Return True if quality comes before performance, or if quality is present and performance is not."""
    if QUALITY not in labels:
        return False
    return PERFORMANCE not in labels or labels.index(QUALITY) < labels.index(PERFORMANCE)


def _workers(configurations: Mapping[str, EngineConfig], engine: str, model: str) -> dict[str, str]:
    """Return each backend with a worker of the engine and the model, and the first configuration ID of it."""
    found: dict[str, str] = {}
    for item in configurations.values():
        if item.engine == engine and item.model == model and item.backend is not None:
            found.setdefault(item.backend, item.id)
    return {backend: found[backend] for backend in BACKEND_ORDER if backend in found}


def _class_backends(workers: Mapping[str, str], selected: RequestClass) -> dict[str, str]:
    """Limit the workers to the backends of the class (DESIGN, section 6.1.2, "Backend").

    A performance request uses each backend. A normal request uses the GPU, and a background
    request the NPU. If the configuration has no worker on that backend, the request uses the
    backends of its configuration.
    """
    if selected is RequestClass.PERFORMANCE:
        return dict(workers)
    preferred = GPU if selected is RequestClass.NORMAL else NPU
    if preferred in workers:
        return {preferred: workers[preferred]}
    return dict(workers)


def select(
    configurations: Mapping[str, EngineConfig],
    defaults: SelectionConfig,
    model_id: str,
    labels: Sequence[str],
) -> Selection:
    """Return the selection of a request with the field model and the ordered preference labels.

    Raise InvalidValueError for an empty model, an unknown label, and for quality with a
    configuration ID. Raise ModelNotFoundError for a model that is not auto and not a
    configuration, and for a selected model with no worker.
    """
    check_labels(labels)
    if not model_id:
        raise InvalidValueError("the field model is missing", "model")
    if model_id == AUTO:
        if not labels:
            labels = defaults.default_preferences
        engine_items = [item for item in configurations.values() if item.engine == defaults.default_engine]
        quality = ACCURATE if wants_accurate(labels) else FAST
        # An engine with only one quality ignores the label quality.
        chosen = [item for item in engine_items if item.quality == quality] or engine_items
        if not chosen:
            raise ModelNotFoundError(model_id)
        engine, model = chosen[0].engine, chosen[0].model
        workers = _workers(configurations, engine, model)
    else:
        item = configurations.get(model_id)
        if item is None:
            raise ModelNotFoundError(model_id)
        if QUALITY in labels:
            raise InvalidValueError("the label quality is not allowed with a configuration ID", "preferences")
        engine, model = item.engine, item.model
        if item.backend is not None:
            workers = {item.backend: item.id}
        else:
            workers = _workers(configurations, engine, model)
    if not workers:
        raise ModelNotFoundError(model_id)
    selected = request_class(labels)
    used = _class_backends(workers, selected)
    max_chunk_s = min(configurations[configuration_id].max_chunk_s for configuration_id in used.values())
    return Selection(
        model_id=model_id,
        engine=engine,
        model=model,
        request_class=selected,
        workers=used,
        max_chunk_s=max_chunk_s,
    )
