"""The chunk scheduler: which request gets the next chunk on a free slot (DESIGN, section 6.1.3).

The scheduler has one slot for the GPU and one for the NPU. Each slot runs one chunk. A request
runs all its chunks on the slots of its workers, one chunk at a time. A chunk of a combined
request uses both slots, and starts only when both are free. The rules in order: priority,
grace, normal. The scheduler only selects. The service starts the chunk and tells the
scheduler when it ends.
"""
from __future__ import annotations

from gustaw_audio_service.main.clock import Clock
from gustaw_audio_service.main.requests import Request, RequestList
from gustaw_audio_service.main.selection import RequestClass
from gustaw_audio_service.shared import BACKENDS, GPU


class ChunkScheduler:
    """The slots, the grace time and the normal requests that keep a slot. grace_s is PRIORITY_GRACE."""

    def __init__(self, requests: RequestList, grace_s: float, clock: Clock) -> None:
        self._requests = requests
        self._grace_s = grace_s
        self._clock = clock
        self._busy: dict[str, Request | None] = {backend: None for backend in BACKENDS}
        # A normal request that started keeps its slots against the other normal requests.
        self._holders: dict[str, Request] = {}
        # The chunks of priority requests that run, also of requests that ended.
        self._priority_running = 0
        self._grace_end: float | None = None

    def busy(self, backend: str) -> Request | None:
        """Return the request whose chunk runs on the slot, else None."""
        return self._busy[backend]

    def grace_remaining(self) -> float:
        """Return the seconds until the end of the grace time, or 0 if no grace time runs."""
        if self._grace_end is None:
            return 0.0
        return max(0.0, self._grace_end - self._clock.now())

    def next_request(self, backend: str) -> Request | None:
        """Return the request that gets the next chunk on the free slot of the backend, else None.

        The chunk of the request uses each slot of request.selection.backends.
        """
        if self._busy[backend] is not None:
            return None
        # Rule 1: each slot stays locked while a chunk of a priority request runs, also after its end.
        if self._priority_running > 0:
            return None
        listed = self._requests.requests
        # Rule 1: the oldest priority request is in work from its acceptance, also during its decode.
        for request in listed:
            if request.request_class is RequestClass.PRIORITY:
                return request if self._can_start(request, backend) else None
        # Rule 3: a normal request that started keeps its slot against the other normal requests.
        holder = self._holders.get(backend)
        if holder is not None:
            return holder if self._can_start_normal(holder, backend) else None
        for request in listed:
            if self._can_start_normal(request, backend):
                return request
        return None

    def _can_start(self, request: Request, backend: str) -> bool:
        """Return True if a chunk of the request can start now, with each slot of the request free."""
        backends = request.selection.backends
        return (
            request.ready
            and bool(request.pending)
            and request.running == 0
            and backend in backends
            and all(self._busy[item] is None for item in backends)
        )

    def _can_start_normal(self, request: Request, backend: str) -> bool:
        """Return True if a chunk of the normal request can start now.

        Rule 2: in the grace time, no chunk of a normal request starts on the GPU. Rule 3: a slot
        that another normal request keeps is not free for it.
        """
        if request.request_class is not RequestClass.NORMAL or not self._can_start(request, backend):
            return False
        backends = request.selection.backends
        if GPU in backends and self.grace_remaining() > 0:
            return False
        return all(self._holders.get(item, request) is request for item in backends)

    def start(self, request: Request) -> None:
        """Note that a chunk of the request starts on each slot of the request."""
        backends = request.selection.backends
        for backend in backends:
            if self._busy[backend] is not None:
                raise RuntimeError(f"the slot {backend} runs a chunk")
        for backend in backends:
            self._busy[backend] = request
            if request.request_class is RequestClass.NORMAL:
                self._holders[backend] = request
        request.running += 1
        request.started = True
        if request.request_class is RequestClass.PRIORITY:
            self._priority_running += 1

    def end(self, request: Request) -> None:
        """Note that the chunk of the request on its slots ended."""
        backends = request.selection.backends
        for backend in backends:
            if self._busy[backend] is not request:
                raise RuntimeError(f"the slot {backend} does not run a chunk of this request")
        for backend in backends:
            self._busy[backend] = None
        request.running -= 1
        if request.request_class is RequestClass.PRIORITY:
            self._priority_running -= 1
            if not request.active and request.running == 0:
                self._start_grace()

    def request_ended(self, request: Request) -> None:
        """Note that the request left the request list: done, failed or cancelled."""
        for backend in [backend for backend, holder in self._holders.items() if holder is request]:
            del self._holders[backend]
        # A priority request with no chunk that started does not use the GPU: it starts no grace time.
        if request.request_class is RequestClass.PRIORITY and request.started and request.running == 0:
            self._start_grace()

    def _start_grace(self) -> None:
        """Start the grace time: the last chunk of a priority request with a chunk that started ended."""
        end = self._clock.now() + self._grace_s
        if self._grace_end is None or end > self._grace_end:
            self._grace_end = end
