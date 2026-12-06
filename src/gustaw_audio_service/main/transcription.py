"""The interface of the transcription of one request, from its acceptance to its result (DESIGN, section 6.2.6).

The api uses only this interface. ScheduledTranscriptionService of service.py implements it with
the selection, the request list, the chunk scheduler, the decoder, the splitter, the worker
pool and the merger.
"""
from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from gustaw_audio_service.main.merger import Transcript
from gustaw_audio_service.main.selection import Selection


class RequestState(enum.Enum):
    """The state of a request. The values are the values of the field status of a job."""

    # Accepted: the decode, the split, or the wait for the first chunk.
    QUEUED = "queued"
    # The first chunk started.
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class TranscriptionForm:
    """The form fields of a request that the transcription uses.

    language and prompt are None if the form does not have them. priority is True for a
    priority request. audio_preprocessing is True if the workers get only the speech parts.
    """

    model: str
    language: str | None = None
    prompt: str | None = None
    priority: bool = True
    audio_preprocessing: bool = True


class RequestHandle(ABC):
    """One accepted request. Use it in the event loop of the main process."""

    @property
    @abstractmethod
    def selection(self) -> Selection:
        """Return the selection of the request."""

    @property
    @abstractmethod
    def status(self) -> RequestState:
        """Return the state. A cancelled request keeps the state of its cancellation."""

    @property
    @abstractmethod
    def cancelled(self) -> bool:
        """Return True after cancel of a request that was not done or failed."""

    @property
    @abstractmethod
    def chunks_done(self) -> int:
        """Return the number of chunks with a result."""

    @property
    @abstractmethod
    def chunks_total(self) -> int | None:
        """Return the number of chunks, or None before the split."""

    @property
    @abstractmethod
    def configurations(self) -> Sequence[str]:
        """Return the configuration IDs of the workers of the request: the primary, then the guard if any."""

    @property
    @abstractmethod
    def error(self) -> Exception | None:
        """Return the error of a failed request, else None."""

    @property
    @abstractmethod
    def transcript(self) -> Transcript | None:
        """Return the transcript of a done request, else None."""

    @abstractmethod
    async def result(self) -> Transcript:
        """Wait for the end of the request and return its transcript.

        Raise the error of a failed request: DecodeFailedError, RequestChunkFailedError, or
        another error for a failure that section 6.1.1 does not name. Raise RequestCancelledError
        after cancel. A cancellation of the call does not cancel the request: call cancel.
        """

    @abstractmethod
    def cancel(self) -> None:
        """Cancel the request (DESIGN, section 6.1.1, "Cancellation"). A done or failed request does not change.

        The request leaves the request list at once. Its chunks that did not start do not run.
        A chunk that runs is not stopped, and its result is ignored.
        """


class TranscriptionService(ABC):
    """Accept requests and transcribe them. Use it in the event loop of the main process."""

    @abstractmethod
    async def submit(self, upload: bytes, form: TranscriptionForm) -> RequestHandle:
        """Select the configuration, add the request to the request list and start its decode.

        Return at once, before the decode. Raise InvalidValueError or ModelNotFoundError for
        the fields, also InvalidValueError for a language that a worker of the configuration
        does not accept, and RequestListFullError if the request list is full. Raise
        RuntimeError after close.
        """

    @abstractmethod
    def close(self) -> None:
        """Cancel each request in the request list. The service accepts no request after close."""
