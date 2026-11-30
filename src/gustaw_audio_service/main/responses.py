"""The JSON bodies of the api: the result, the error form, the job and the model list (DESIGN, section 6.1.1).

The functions make plain JSON values. They do no I/O.
"""
from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence

from gustaw_audio_service.config import EngineConfig
from gustaw_audio_service.main.errors import InternalServerError, ServiceError
from gustaw_audio_service.main.merger import Transcript
from gustaw_audio_service.main.selection import AUTO
from gustaw_audio_service.shared import Capabilities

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


def model_entries(
    configurations: Mapping[str, EngineConfig],
    capabilities: Mapping[str, Capabilities],
    default_engine: str,
    created: int,
) -> JsonObject:
    """Return the OpenAI list form of the allowed configurations and of auto.

    capabilities gives the capabilities of each configuration ID. A configuration without an
    entry in capabilities is not in the list. created is the start time of the service in Unix seconds.
    """
    data: list[JsonValue] = []
    for item in configurations.values():
        item_capabilities = capabilities.get(item.id)
        if item_capabilities is None:
            continue
        entry: JsonObject = {
            "id": item.id,
            "object": "model",
            "created": created,
            "owned_by": OWNER,
            "engine": item.engine,
            "model_name": item.model,
        }
        if item.backend is not None:
            entry["backend"] = item.backend
        names: list[JsonValue] = list(item_capabilities.names())
        entry.update({"quality": item.quality, "max_chunk_s": item.max_chunk_s, "capabilities": names})
        data.append(entry)
    data.append({"id": AUTO, "object": "model", "created": created, "owned_by": OWNER, "engine": default_engine})
    return {"object": "list", "data": data}


def configuration_capabilities(
    configurations: Mapping[str, EngineConfig], worker_capabilities: Mapping[str, Capabilities]
) -> dict[str, Capabilities]:
    """Return the capabilities of each configuration.

    worker_capabilities gives the capabilities of each configuration with a worker. A
    configuration with a backend and no worker gets no entry. A configuration with no backend
    gets the capabilities of the first worker of the same engine and model. A configuration
    with no such worker gets no entry.
    """
    result: dict[str, Capabilities] = {}
    for item in configurations.values():
        if item.id in worker_capabilities:
            result[item.id] = worker_capabilities[item.id]
            continue
        if item.backend is not None:
            continue
        for other in configurations.values():
            if (other.engine, other.model) == (item.engine, item.model) and other.id in worker_capabilities:
                result[item.id] = worker_capabilities[other.id]
                break
    return result
