"""The clock of the chunk scheduler. The tests use a fake clock: the grace time then needs no wait."""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod


class Clock(ABC):
    """A monotonic time in seconds and a wait. Use it in the event loop of the main process."""

    @abstractmethod
    def now(self) -> float:
        """Return the monotonic time in seconds."""

    @abstractmethod
    async def sleep(self, seconds: float) -> None:
        """Wait for the number of seconds."""


class LoopClock(Clock):
    """The clock of the running event loop."""

    def now(self) -> float:
        return asyncio.get_running_loop().time()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)
