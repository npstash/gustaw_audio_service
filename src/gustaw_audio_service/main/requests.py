"""The request list: the accepted requests, their state and the limits (DESIGN, section 6.1.3, "Request list").

A request enters the list at once, before its decode. It leaves the list when it is done, when
it fails and when it is cancelled. A request that decodes counts against the limits.
The decoded audio of the requests in the list counts against MAX_TOTAL_AUDIO.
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
from gustaw_audio_service.shared import SAMPLE_RATE, ChunkResult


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
        # The number of chunks of this request that run on its slot: 0 or 1. It counts also after the end.
        self.running = 0
        # True after the first chunk of this request started on a slot.
        self.started = False
        # The chunk results in the order of the chunks.
        self.results: list[tuple[Chunk, ChunkResult]] = []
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
    """The accepted requests in the order of acceptance, with the limits of the request list.

    max_total_audio_s is MAX_TOTAL_AUDIO, or None for no limit of the audio time.
    priority_audio_reserve_s is PRIORITY_AUDIO_RESERVE: only priority requests can use it.
    """

    def __init__(
        self,
        limit: int,
        non_priority_limit: int,
        retry_after_s: int,
        max_total_audio_s: float | None = None,
        priority_audio_reserve_s: float = 0.0,
    ) -> None:
        if limit < 1 or not 0 <= non_priority_limit <= limit:
            raise ValueError("the limits of the request list are not valid")
        if max_total_audio_s is not None and not 0 <= priority_audio_reserve_s < max_total_audio_s:
            raise ValueError("the audio limits of the request list are not valid")
        self._limit = limit
        self._non_priority_limit = non_priority_limit
        self._retry_after_s = retry_after_s
        self._max_total_samples = None if max_total_audio_s is None else int(max_total_audio_s * SAMPLE_RATE)
        self._reserve_samples = int(priority_audio_reserve_s * SAMPLE_RATE)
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
        if selection.request_class is not RequestClass.PRIORITY:
            others = sum(1 for item in self._requests if item.request_class is not RequestClass.PRIORITY)
            if others >= self._non_priority_limit:
                raise RequestListFullError(self._retry_after_s)
        self._numbers += 1
        request = Request(self._numbers, selection, language, prompt)
        self._requests.append(request)
        return request

    def free_samples(self, request: Request) -> int | None:
        """Return the samples of decoded audio that the request can have, or None with no limit.

        The value is MAX_TOTAL_AUDIO, less PRIORITY_AUDIO_RESERVE for a request that is not a
        priority request, less the decoded audio of the other requests in the list. It is not
        less than zero.
        """
        if self._max_total_samples is None:
            return None
        allowed = self._max_total_samples
        if request.request_class is not RequestClass.PRIORITY:
            allowed -= self._reserve_samples
        used = sum(
            item.audio.sample_count
            for item in self._requests
            if item is not request and item.audio is not None and not item.audio.closed
        )
        return max(0, allowed - used)

    def remove(self, request: Request) -> None:
        """Remove the request. A request that is not in the list has no effect."""
        if request in self._requests:
            self._requests.remove(request)
