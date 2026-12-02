"""The JSON bodies of the api: the result, the error form, the job and the model list (DESIGN, section 6.1.1).

The functions make plain JSON values. They do no I/O.
"""
from __future__ import annotations

import enum
from collections.abc import Sequence

from gustaw_audio_service.config import EngineConfig
from gustaw_audio_service.main.errors import InternalServerError, ServiceError
from gustaw_audio_service.main.merger import Transcript
from gustaw_audio_service.main.selection import AUTO, DEFAULT, Catalog

type JsonValue = str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]

# The number of decimals of each time in seconds of a result.
TIME_DECIMALS: int = 3
# The value of owned_by of each model entry.
OWNER: str = "gustaw_audio_service"


class ResponseFormat(enum.Enum):
    """The values of the form field response_format."""

    JSON = "json"
    VERBOSE_JSON = "verbose_json"


class SpeakersMode(enum.Enum):
    """The values of the form field speakers."""

    NONE = "none"
    IDENTIFY = "identify"
    DIARIZE = "diarize"


def _seconds(value: float) -> float:
    return round(value, TIME_DECIMALS)


def format_result(transcript: Transcript, configurations: Sequence[str], response_format: ResponseFormat) -> JsonObject:
    """Return the result of a request in the response format.

    configurations are the IDs of the configurations that did the work, for the field model.
    json gives only text. The result has no word list.
    """
    if response_format is ResponseFormat.JSON:
        return {"text": transcript.text}
    segments: list[JsonValue] = [
        {
            "start": _seconds(segment.start),
            "end": _seconds(segment.end),
            "text": segment.text,
            "language": segment.language,
        }
        for segment in transcript.segments
    ]
    warnings: list[JsonValue] = [{"code": item.code, "message": item.message} for item in transcript.warnings]
    models: list[JsonValue] = list(configurations)
    return {
        "text": transcript.text,
        "language": transcript.language,
        "duration": _seconds(transcript.duration_s),
        "segments": segments,
        "model": models,
        "warnings": warnings,
    }


def error_object(error: ServiceError) -> JsonObject:
    """Return the inner object of the error form: message, type, code and param."""
    return {"message": error.message, "type": error.error_type, "code": error.code, "param": error.param}


def error_body(error: ServiceError) -> JsonObject:
    """Return the OpenAI error form of the error."""
    return {"error": error_object(error)}


def service_error(error: BaseException) -> ServiceError:
    """Return the error itself if it is a ServiceError, else InternalServerError with the error as the cause."""
    return error if isinstance(error, ServiceError) else InternalServerError(error)


def _fixed_parts(item: EngineConfig) -> JsonObject:
    """Return the added fields of the fixed parts of a configuration: engine, model_name, backend."""
    fields: JsonObject = {}
    if item.engine is not None:
        fields["engine"] = item.engine
    if item.model is not None:
        fields["model_name"] = item.model
    if item.backend is not None:
        fields["backend"] = item.backend
    return fields


def _candidates(catalog: Catalog, model_id: str) -> list[JsonValue]:
    return [worker.configuration_id for worker in catalog.candidates(model_id)]


def model_entries(catalog: Catalog, created: int) -> JsonObject:
    """Return the OpenAI list form of the configurations, of auto and of default (DESIGN, section 6.1.1).

    A worker has its properties. A configuration with open parts has its fixed parts and its
    candidates, and no entry with no candidate. created is the start time of the service in Unix seconds.
    """
    workers = {worker.configuration_id: worker for worker in catalog.workers}
    data: list[JsonValue] = []

    def entry(model_id: str) -> JsonObject:
        return {"id": model_id, "object": "model", "created": created, "owned_by": OWNER}

    for item in catalog.configurations.values():
        worker = workers.get(item.id)
        if worker is not None:
            traits: list[JsonValue] = list(worker.traits)
            names: list[JsonValue] = list(worker.capabilities.names())
            data.append(
                {
                    **entry(item.id),
                    "engine": worker.engine,
                    "model_name": worker.model,
                    "backend": worker.backend,
                    "traits": traits,
                    "max_chunk_s": worker.max_chunk_s,
                    "capabilities": names,
                }
            )
        elif not item.is_worker:
            candidates = _candidates(catalog, item.id)
            if candidates:
                data.append({**entry(item.id), **_fixed_parts(item), "candidates": candidates})
    data.append({**entry(AUTO), "candidates": _candidates(catalog, AUTO)})
    default = catalog.configurations[catalog.default_config]
    data.append({**entry(DEFAULT), **_fixed_parts(default), "candidates": _candidates(catalog, DEFAULT)})
    return {"object": "list", "data": data}
