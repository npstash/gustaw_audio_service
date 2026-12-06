"""The form of a transcription request: the read of the multipart body and the check of the fields (DESIGN, section 6.1.1, "Request").

read_form reads the parts of the body with a limit of the size. parse_fields checks the text
fields. An unknown field has no effect. A known field that is two times in the form gives 400.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from aiohttp import BodyPartReader, web

from gustaw_audio_service.config import BYTES_PER_MB
from gustaw_audio_service.main.errors import InvalidValueError, UploadTooLargeError
from gustaw_audio_service.main.responses import ResponseFormat, SpeakersMode
from gustaw_audio_service.main.transcription import TranscriptionForm

FILE_FIELD: str = "file"
TEXT_FIELDS: frozenset[str] = frozenset(
    {"model", "language", "prompt", "response_format", "speakers", "priority", "audio_preprocessing"}
)
# The values of a boolean field.
TRUE: str = "true"
FALSE: str = "false"
# The maximum size of one text field, in bytes.
MAX_FIELD_BYTES: int = 64 * 1024
# The size of the body above the upload limit for the text fields, the unknown fields and the part headers.
FORM_OVERHEAD_BYTES: int = 1024 * 1024
# FORM_READ_CHUNK: the size of one read of a part.
READ_CHUNK_BYTES: int = 64 * 1024
MULTIPART_TYPE: str = "multipart/form-data"


def upload_limit_bytes(max_upload_mb: float) -> int:
    """Return MAX_UPLOAD in bytes."""
    return int(max_upload_mb * BYTES_PER_MB)


def body_limit_bytes(max_upload_mb: float) -> int:
    """Return the maximum size of the body of a request: MAX_UPLOAD and FORM_OVERHEAD_BYTES."""
    return upload_limit_bytes(max_upload_mb) + FORM_OVERHEAD_BYTES


@dataclass(frozen=True)
class ApiForm:
    """The checked form of a request."""

    upload: bytes
    form: TranscriptionForm
    response_format: ResponseFormat
    speakers: SpeakersMode


def _optional(fields: Mapping[str, str], name: str) -> str | None:
    """Return the value with no white space at the ends, or None for a missing or empty field."""
    value = fields.get(name)
    if value is None or not value.strip():
        return None
    return value.strip()


def _boolean(fields: Mapping[str, str], name: str, default: bool) -> bool:
    """Return the value of a boolean field: TRUE or FALSE, else default for a missing or empty field.

    Raise InvalidValueError for another value.
    """
    value = _optional(fields, name)
    if value is None:
        return default
    if value not in (TRUE, FALSE):
        raise InvalidValueError(f"the field {name} must be {TRUE} or {FALSE}, not {value!r}", name)
    return value == TRUE


def parse_fields(fields: Mapping[str, str], upload: bytes | None) -> ApiForm:
    """Check the text fields and the upload. Raise InvalidValueError for a missing or bad field.

    The value of model goes unchanged to the selection. An empty or missing language, prompt,
    response_format, speakers, priority or audio_preprocessing counts as not given. The language goes in lowercase.
    """
    if upload is None:
        raise InvalidValueError("the field file is missing", FILE_FIELD)
    model = fields.get("model")
    if model is None:
        raise InvalidValueError("the field model is missing", "model")
    format_value = _optional(fields, "response_format") or ResponseFormat.JSON.value
    try:
        response_format = ResponseFormat(format_value)
    except ValueError:
        allowed = ", ".join(item.value for item in ResponseFormat)
        raise InvalidValueError(
            f"the response_format {format_value!r} is not known; allowed: {allowed}", "response_format"
        ) from None
    speakers_value = _optional(fields, "speakers") or SpeakersMode.NONE.value
    try:
        speakers = SpeakersMode(speakers_value)
    except ValueError:
        allowed = ", ".join(item.value for item in SpeakersMode)
        raise InvalidValueError(f"the speakers value {speakers_value!r} is not known; allowed: {allowed}", "speakers") from None
    priority = _boolean(fields, "priority", True)
    audio_preprocessing = _boolean(fields, "audio_preprocessing", True)
    language = _optional(fields, "language")
    form = TranscriptionForm(
        model=model.strip(),
        language=language.lower() if language is not None else None,
        prompt=_optional(fields, "prompt"),
        priority=priority,
        audio_preprocessing=audio_preprocessing,
    )
    return ApiForm(upload=upload, form=form, response_format=response_format, speakers=speakers)


class _Budget:
    """The bytes of the body that a request can still send."""

    def __init__(self, upload_limit: int, body_limit: int) -> None:
        self.upload_limit = upload_limit
        self.remaining = body_limit

    def take(self, size: int) -> None:
        self.remaining -= size
        if self.remaining < 0:
            raise UploadTooLargeError(self.upload_limit)


async def _read_part(part: BodyPartReader, limit: int, budget: _Budget, too_large: Exception) -> bytes:
    """Read the part. Raise too_large if it has more than limit bytes."""
    data = bytearray()
    while True:
        chunk = await part.read_chunk(READ_CHUNK_BYTES)
        if not chunk:
            return bytes(data)
        budget.take(len(chunk))
        data.extend(chunk)
        if len(data) > limit:
            raise too_large


async def _drain_part(part: BodyPartReader, budget: _Budget) -> None:
    while True:
        chunk = await part.read_chunk(READ_CHUNK_BYTES)
        if not chunk:
            return
        budget.take(len(chunk))


async def read_form(request: web.Request, max_upload_mb: float) -> ApiForm:
    """Read the multipart body of the request and check it with parse_fields.

    Raise UploadTooLargeError for a file over MAX_UPLOAD or a body over body_limit_bytes, and
    InvalidValueError for a body that is not a multipart form or a bad field.
    """
    upload_limit = upload_limit_bytes(max_upload_mb)
    body_limit = body_limit_bytes(max_upload_mb)
    if request.content_length is not None and request.content_length > body_limit:
        raise UploadTooLargeError(upload_limit)
    if request.content_type != MULTIPART_TYPE:
        raise InvalidValueError(f"the body must be {MULTIPART_TYPE}")
    budget = _Budget(upload_limit, body_limit)
    fields: dict[str, str] = {}
    upload: bytes | None = None
    try:
        reader = await request.multipart()
        while True:
            part = await reader.next()
            if part is None:
                break
            if not isinstance(part, BodyPartReader):
                raise InvalidValueError("a nested multipart part is not allowed")
            name = part.name
            if name == FILE_FIELD:
                if upload is not None:
                    raise InvalidValueError("the field file is two times in the form", FILE_FIELD)
                upload = await _read_part(part, upload_limit, budget, UploadTooLargeError(upload_limit))
            elif name is not None and name in TEXT_FIELDS:
                if name in fields:
                    raise InvalidValueError(f"the field {name} is two times in the form", name)
                too_long = InvalidValueError(f"the field {name} is longer than {MAX_FIELD_BYTES} bytes", name)
                data = await _read_part(part, MAX_FIELD_BYTES, budget, too_long)
                try:
                    fields[name] = data.decode("utf-8")
                except UnicodeDecodeError:
                    raise InvalidValueError(f"the field {name} is not UTF-8 text", name) from None
            else:
                await _drain_part(part, budget)
    except ValueError as error:
        # aiohttp raises ValueError for a body that is not a valid multipart form.
        raise InvalidValueError(f"the multipart form is not valid: {error}") from error
    return parse_fields(fields, upload)
