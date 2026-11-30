"""The request list: the accepted requests, their state and the limits (DESIGN, section 6.1.3, "Request list").

A request enters the list at once, before its decode. It leaves the list when it is done, when
it fails and when it is cancelled. A request that decodes counts against the limits.
"""
from __future__ import annotations

import asyncio
import enum
from collections import deque
from collections.abc import Sequence

from gustaw_audio_service.main.chunks import Chunk
from gustaw_audio_service.main.decoder import DecodedAudio
from gustaw_audio_service.main.errors import RequestListFullError
from gustaw_audio_service.main.merger import Transcript
from gustaw_audio_service.main.selection import RequestClass, Selection
from gustaw_audio_service.main.transcription import RequestState
from gustaw_audio_service.shared import ChunkResult


class Phase(enum.Enum):
    """The step of a request in the main process."""

    DECODING = "decoding"
    SPLITTING = "splitting"
    # The chunks are ready for the chunk scheduler.
    READY = "ready"
    # Done, failed or cancelled. The request is not in the request list.
    ENDED = "ended"


class Request:
    """The state of one accepted request. number gives the order of acceptance."""

    def __init__(self, number: int, selection: Selection, language: str | None, prompt: str | None) -> None:
        self.number = number
        self.selection = selection
        self.language = language
        self.prompt = prompt
        self.state = RequestState.QUEUED
        self.phase = Phase.DECODING
        self.cancelled = False
        self.audio: DecodedAudio | None = None
        self.chunks_total: int | None = None
        # The chunks that did not start, in the order of the audio.
        self.pending: deque[Chunk] = deque()
        # The number of chunks of this request that run on a slot. It counts also after the end.
        self.running = 0
        # True after the first chunk of this request started on a slot.
        self.started = False
        self.results: list[tuple[Chunk, ChunkResult]] = []
        self.configurations: list[str] = []
        self.transcript: Transcript | None = None
        self.error: Exception | None = None
        self.ended = asyncio.Event()

    @property
    def request_class(self) -> RequestClass:
        return self.selection.request_class

    @property
    def active(self) -> bool:
        """Return True while the request is in the request list."""
        return self.phase is not Phase.ENDED

    @property
    def ready(self) -> bool:
        """Return True after the split, while the request is in the request list."""
        return self.phase is Phase.READY

    def set_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Keep the chunks of the split. The request is then ready."""
        self.pending = deque(chunks)
        self.chunks_total = len(chunks)
        self.phase = Phase.READY

    def close_audio(self) -> None:
        """Close the decoded audio, if the request has it."""
        if self.audio is not None:
            self.audio.close()


class RequestList:
    """The accepted requests in the order of acceptance, with REQUEST_LIMIT and NON_PERFORMANCE_REQUEST_LIMIT."""

    def __init__(self, limit: int, non_performance_limit: int, retry_after_s: int) -> None:
        if limit < 1 or not 0 <= non_performance_limit <= limit:
            raise ValueError("the limits of the request list are not valid")
        self._limit = limit
        self._non_performance_limit = non_performance_limit
        self._retry_after_s = retry_after_s
        self._requests: list[Request] = []
        self._numbers = 0

    @property
    def requests(self) -> tuple[Request, ...]:
        """Return the requests in the order of acceptance."""
        return tuple(self._requests)

    def __len__(self) -> int:
        return len(self._requests)

    def add(self, selection: Selection, language: str | None, prompt: str | None) -> Request:
        """Accept a request. Raise RequestListFullError if a limit does not allow it."""
        if len(self._requests) >= self._limit:
            raise RequestListFullError(self._retry_after_s)
        if selection.request_class is not RequestClass.PERFORMANCE:
            others = sum(1 for item in self._requests if item.request_class is not RequestClass.PERFORMANCE)
            if others >= self._non_performance_limit:
                raise RequestListFullError(self._retry_after_s)
        self._numbers += 1
        request = Request(self._numbers, selection, language, prompt)
        self._requests.append(request)
        return request

    def remove(self, request: Request) -> None:
        """Remove the request. A request that is not in the list has no effect."""
        if request in self._requests:
            self._requests.remove(request)
