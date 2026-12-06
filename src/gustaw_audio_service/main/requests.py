"""The request list: the accepted requests, their state and the limits (DESIGN, section 6.1.3, "Request list").

A request enters the list at once, before its decode. It leaves the list when it is done, when
it fails and when it is cancelled. A request that decodes counts against the limits.
The memory of the requests in the list counts against MAX_REQUEST_MEMORY: the upload until the
end of the decode, then the decoded audio.
"""
from __future__ import annotations

import asyncio
import enum
from collections import deque
from collections.abc import Sequence

from gustaw_audio_service.main.chunks import Chunk
from gustaw_audio_service.main.decoder import SAMPLE_DTYPE, DecodedAudio
from gustaw_audio_service.main.errors import RequestListFullError, RequestMemoryError
from gustaw_audio_service.main.merger import Transcript
from gustaw_audio_service.main.selection import RequestClass, Selection
from gustaw_audio_service.main.transcription import RequestState
from gustaw_audio_service.main.vad import Speech
from gustaw_audio_service.shared import ChunkResult

# The bytes of one sample of the decoded audio.
SAMPLE_BYTES: int = SAMPLE_DTYPE.itemsize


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

    def __init__(
        self,
        number: int,
        selection: Selection,
        language: str | None,
        prompt: str | None,
        upload_bytes: int = 0,
        audio_preprocessing: bool = True,
    ) -> None:
        self.number = number
        # True if the workers get only the speech parts of each chunk.
        self.audio_preprocessing = audio_preprocessing
        # The speech parts of each chunk with speech, by chunk index, in samples from the start of the chunk.
        self.speech: dict[int, tuple[Speech, ...]] = {}
        # The size of the upload. The service sets it to 0 at the end of the decode.
        self.upload_bytes = upload_bytes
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

    @property
    def memory_bytes(self) -> int:
        """Return the memory of the request: the upload and the decoded audio that is not closed."""
        audio = self.audio
        decoded = 0 if audio is None or audio.closed else audio.sample_count * SAMPLE_BYTES
        return self.upload_bytes + decoded

    def close_audio(self) -> None:
        """Close the decoded audio, if the request has it."""
        if self.audio is not None:
            self.audio.close()


class RequestList:
    """The accepted requests in the order of acceptance, with the limits of the request list.

    max_memory_bytes is MAX_REQUEST_MEMORY, or None for no limit of the memory.
    priority_reserve_bytes is PRIORITY_MEMORY_RESERVE: only priority requests can use it.
    """

    def __init__(
        self,
        limit: int,
        non_priority_limit: int,
        retry_after_s: int,
        max_memory_bytes: int | None = None,
        priority_reserve_bytes: int = 0,
    ) -> None:
        if limit < 1 or not 0 <= non_priority_limit <= limit:
            raise ValueError("the limits of the request list are not valid")
        if max_memory_bytes is not None and not 0 <= priority_reserve_bytes < max_memory_bytes:
            raise ValueError("the memory limits of the request list are not valid")
        self._limit = limit
        self._non_priority_limit = non_priority_limit
        self._retry_after_s = retry_after_s
        self._max_memory_bytes = max_memory_bytes
        self._reserve_bytes = priority_reserve_bytes
        self._requests: list[Request] = []
        self._numbers = 0

    @property
    def requests(self) -> tuple[Request, ...]:
        """Return the requests in the order of acceptance."""
        return tuple(self._requests)

    def __len__(self) -> int:
        return len(self._requests)

    def add(
        self,
        selection: Selection,
        language: str | None,
        prompt: str | None,
        upload_bytes: int = 0,
        audio_preprocessing: bool = True,
    ) -> Request:
        """Accept a request with an upload of upload_bytes.

        Raise RequestListFullError if a count limit does not allow it. Raise RequestMemoryError if
        the upload is larger than the free memory of its class.
        """
        if len(self._requests) >= self._limit:
            raise RequestListFullError(self._retry_after_s)
        if selection.request_class is not RequestClass.PRIORITY:
            others = sum(1 for item in self._requests if item.request_class is not RequestClass.PRIORITY)
            if others >= self._non_priority_limit:
                raise RequestListFullError(self._retry_after_s)
        free = self._free_bytes(selection.request_class, None)
        if free is not None and upload_bytes > free:
            raise RequestMemoryError(free)
        self._numbers += 1
        request = Request(self._numbers, selection, language, prompt, upload_bytes, audio_preprocessing)
        self._requests.append(request)
        return request

    def free_bytes(self, request: Request) -> int | None:
        """Return the memory that the request can have, or None with no limit.

        The value is MAX_REQUEST_MEMORY, less PRIORITY_MEMORY_RESERVE for a request that is not a
        priority request, less the memory of the other requests in the list. It is not less than zero.
        """
        return self._free_bytes(request.request_class, request)

    def _free_bytes(self, request_class: RequestClass, request: Request | None) -> int | None:
        if self._max_memory_bytes is None:
            return None
        allowed = self._max_memory_bytes
        if request_class is not RequestClass.PRIORITY:
            allowed -= self._reserve_bytes
        used = sum(item.memory_bytes for item in self._requests if item is not request)
        return max(0, allowed - used)

    def remove(self, request: Request) -> None:
        """Remove the request. A request that is not in the list has no effect."""
        if request in self._requests:
            self._requests.remove(request)
