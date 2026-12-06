"""The JSON bodies of the api: the result, the error form, the job and the model list (DESIGN, section 6.1.1).

The functions make plain JSON values. They do no I/O.
"""
from __future__ import annotations

import enum
from collections.abc import Sequence

from gustaw_audio_service.main.errors import InternalServerError, ServiceError
from gustaw_audio_service.main.merger import Transcript
from gustaw_audio_service.main.selection import Catalog

type JsonValue = str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]

# TIME_DECIMALS: the number of decimals of each time in seconds of a result.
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


def model_entries(catalog: Catalog, created: int) -> JsonObject:
    """Return the OpenAI list form of the configurations, then of the aliases (DESIGN, section 6.1.1).

    A worker configuration has the properties of its worker. A combined configuration has its
    primary, its guard and its maximum chunk length. An alias has the ID of its configuration. created is the start time of the service in Unix seconds.
    """
    data: list[JsonValue] = []

    def entry(model_id: str) -> JsonObject:
        return {"id": model_id, "object": "model", "created": created, "owned_by": OWNER}

    for item in catalog.configurations.values():
        if item.guard is not None:
            data.append(
                {
                    **entry(item.id),
                    "primary": item.primary.configuration_id,
                    "guard": item.guard.configuration_id,
                    "max_chunk_s": item.max_chunk_s,
                }
            )
            continue
        worker = item.primary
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
    for alias, target in catalog.aliases.items():
        data.append({**entry(alias), "alias_of": target})
    return {"object": "list", "data": data}
