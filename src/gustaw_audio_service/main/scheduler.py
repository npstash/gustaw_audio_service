"""The chunk scheduler: which request gets the next chunk on a free slot (DESIGN, section 6.1.3).

The scheduler has one slot for the GPU and one for the NPU. Each slot runs one chunk. The rules
in order: performance, grace, normal, background. The scheduler only selects. The service starts
the chunk and tells the scheduler when it ends.
"""
from __future__ import annotations

from gustaw_audio_service.main.clock import Clock
from gustaw_audio_service.main.requests import Request, RequestList
from gustaw_audio_service.main.selection import BACKEND_ORDER, GPU, RequestClass

# The classes after the performance class, in the order of the rules.
OTHER_CLASSES: tuple[RequestClass, ...] = (RequestClass.NORMAL, RequestClass.BACKGROUND)


class ChunkScheduler:
    """The slots, the grace time and the requests that keep a slot. grace_s is PERFORMANCE_PREFERENCE_REQUEST_GRACE."""

    def __init__(self, requests: RequestList, grace_s: float, clock: Clock) -> None:
        self._requests = requests
        self._grace_s = grace_s
        self._clock = clock
        self._busy: dict[str, Request | None] = {backend: None for backend in BACKEND_ORDER}
        # A normal or background request that started keeps its slot against the requests of its class.
        self._holders: dict[tuple[str, RequestClass], Request] = {}
        # The chunks of performance requests that run, also of requests that ended.
        self._performance_running = 0
        self._grace_end: float | None = None

    def busy(self, backend: str) -> Request | None:
        """Return the request whose chunk runs on the slot, else None."""
        return self._busy[backend]

    def grace_remaining(self) -> float:
        """Return the seconds until the end of the grace time, or 0 if no grace time runs."""
        if self._grace_end is None:
            return 0.0
        return max(0.0, self._grace_end - self._clock.now())

    def _gpu_blocked(self) -> bool:
        """Return True if the GPU takes no chunk of another class than performance."""
        return self._performance_running > 0 or self.grace_remaining() > 0

    def next_request(self, backend: str) -> Request | None:
        """Return the request that gets the next chunk on the free slot of the backend, else None."""
        if self._busy[backend] is not None:
            return None
        listed = self._requests.requests
        # Rule 1: the oldest performance request is in work from its acceptance, also during its decode.
        for request in listed:
            if request.request_class is RequestClass.PERFORMANCE:
                if request.ready and request.pending and backend in request.selection.workers:
                    return request
                return None
        # Rule 2: the grace time. The NPU stays in use.
        if backend == GPU and self._gpu_blocked():
            return None
        # Rules 3 and 4: a normal request before a background request, one chunk at a time.
        for request_class in OTHER_CLASSES:
            holder = self._holders.get((backend, request_class))
            if holder is not None and self._can_start(holder, backend):
                return holder
            if holder is not None:
                continue
            for request in listed:
                if request.request_class is request_class and self._can_start(request, backend):
                    return request
        return None

    @staticmethod
    def _can_start(request: Request, backend: str) -> bool:
        return request.ready and bool(request.pending) and request.running == 0 and backend in request.selection.workers

    def start(self, backend: str, request: Request) -> None:
        """Note that a chunk of the request starts on the slot of the backend."""
        if self._busy[backend] is not None:
            raise RuntimeError(f"the slot {backend} runs a chunk")
        self._busy[backend] = request
        request.running += 1
        request.started = True
        if request.request_class is RequestClass.PERFORMANCE:
            self._performance_running += 1
        else:
            self._holders[(backend, request.request_class)] = request

    def end(self, backend: str, request: Request) -> None:
        """Note that the chunk of the request on the slot of the backend ended."""
        if self._busy[backend] is not request:
            raise RuntimeError(f"the slot {backend} does not run a chunk of this request")
        self._busy[backend] = None
        request.running -= 1
        if request.request_class is RequestClass.PERFORMANCE:
            self._performance_running -= 1
            if not request.active and request.running == 0:
                self._start_grace()

    def request_ended(self, request: Request) -> None:
        """Note that the request left the request list: done, failed or cancelled."""
        for key in [key for key, holder in self._holders.items() if holder is request]:
            del self._holders[key]
        # A performance request with no chunk that started does not use the GPU: it starts no grace time.
        if request.request_class is RequestClass.PERFORMANCE and request.started and request.running == 0:
            self._start_grace()

    def _start_grace(self) -> None:
        """Start the grace time: the last chunk of a performance request with a chunk that started ended."""
        end = self._clock.now() + self._grace_s
        if self._grace_end is None or end > self._grace_end:
            self._grace_end = end
