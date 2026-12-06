"""Fakes of the decoder, the splitter and the clock for the tests of the service.

An upload is the text "<tag> <chunks>". The fake decoder writes chunks * CHUNK_SAMPLES samples.
Each sample of chunk i has the value tag * 100 + i: the fake worker pool then gives the tag of
each call. The fake splitter cuts the audio at each CHUNK_SAMPLES samples. A test can give both
another chunk length. A gate stops the decode or the split of a tag until the test opens it. A
tag in fail_tags fails after its gate. A fake splitter with a detector gives its speech
probabilities of the full audio.
"""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import numpy

from gustaw_audio_service.main.chunks import Chunk, CutKind
from gustaw_audio_service.main.clock import Clock
from gustaw_audio_service.main.decoder import (
    AUDIO_SUFFIX,
    SAMPLE_DTYPE,
    AudioLimitError,
    DecodedAudio,
    DecodeError,
    Decoder,
)
from gustaw_audio_service.main.splitter import Split, Splitter
from gustaw_audio_service.main.vad import VoiceActivityDetector

CHUNK_SAMPLES: int = 160
# The first byte of an upload that the fake decoder cannot read.
BAD: bytes = b"BAD"


def upload(tag: int, chunks: int = 1) -> bytes:
    """Return the upload of a request with the tag and the number of chunks."""
    return f"{tag} {chunks}".encode()


def chunk_tag(tag: int, index: int) -> float:
    """Return the value of the samples of chunk index of the request with the tag."""
    return float(tag * 100 + index)


class Gates:
    """One gate for each tag. A step with a closed gate waits until open."""

    def __init__(self) -> None:
        self._events: dict[int, asyncio.Event] = {}

    def close(self, tag: int) -> None:
        self._events[tag] = asyncio.Event()

    def open(self, tag: int) -> None:
        self._events.pop(tag, asyncio.Event()).set()

    async def wait(self, tag: int) -> None:
        event = self._events.get(tag)
        if event is not None:
            await event.wait()


def _tag_of(audio: DecodedAudio) -> int:
    return int(round(float(audio.samples()[0]))) // 100


class FakeDecoder(Decoder):
    """folder holds the temporary audio files. cancelled lists the tags of the cancelled decodes.

    The decode of a tag in fail_tags raises DecodeError after its gate. max_samples holds the
    value of max_samples of each decode, by tag. A decode with more samples raises AudioLimitError.
    """

    def __init__(self, folder: Path, chunk_samples: int = CHUNK_SAMPLES) -> None:
        self.folder = folder
        self.chunk_samples = chunk_samples
        self.gates = Gates()
        self.cancelled: list[int] = []
        self.decoded: list[DecodedAudio] = []
        self.fail_tags: set[int] = set()
        self.max_samples: dict[int, int | None] = {}

    async def decode(self, upload: bytes, max_samples: int | None = None) -> DecodedAudio:
        if upload.startswith(BAD):
            raise DecodeError("fake: no audio")
        tag_text, chunks_text = upload.decode().split(" ")
        tag, chunks = int(tag_text), int(chunks_text)
        self.max_samples[tag] = max_samples
        try:
            await self.gates.wait(tag)
        except asyncio.CancelledError:
            self.cancelled.append(tag)
            raise
        if tag in self.fail_tags:
            raise DecodeError("fake: decode failure")
        if max_samples is not None and chunks * self.chunk_samples > max_samples:
            raise AudioLimitError(max_samples)
        samples = numpy.concatenate(
            [numpy.full(self.chunk_samples, chunk_tag(tag, index), dtype=SAMPLE_DTYPE) for index in range(chunks)]
        )
        self.folder.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(suffix=AUDIO_SUFFIX, dir=self.folder)
        with open(handle, "wb") as file:
            file.write(samples.tobytes())
        audio = DecodedAudio(Path(name), samples.size)
        self.decoded.append(audio)
        return audio


class FakeSplitter(Splitter):
    """Cut at each chunk_samples samples. closed_during_split counts the audio closed before split returns.

    With vad, the split gives the speech probabilities of the detector for the full audio.
    """

    def __init__(self, chunk_samples: int = CHUNK_SAMPLES, vad: VoiceActivityDetector | None = None) -> None:
        self.chunk_samples = chunk_samples
        self.vad = vad
        self.gates = Gates()
        self.calls: list[tuple[int, float]] = []
        self.closed_during_split = 0
        self.fail_tags: set[int] = set()

    async def split(self, audio: DecodedAudio, max_chunk_s: float) -> Split:
        tag = _tag_of(audio)
        self.calls.append((tag, max_chunk_s))
        await self.gates.wait(tag)
        if audio.closed:
            self.closed_during_split += 1
        if tag in self.fail_tags:
            raise RuntimeError("fake split failure")
        size = self.chunk_samples
        count = audio.sample_count // size
        chunks = tuple(
            Chunk(index, index * size, (index + 1) * size, 0, CutKind.NONE if index == 0 else CutKind.SILENCE)
            for index in range(count)
        )
        probabilities = None if self.vad is None else self.vad.speech_probabilities(numpy.array(audio.samples()))
        return Split(chunks, probabilities)


class FakeClock(Clock):
    """A clock that moves only with advance."""

    def __init__(self) -> None:
        self.time = 1000.0
        self._sleepers: list[tuple[float, asyncio.Future[None]]] = []

    def now(self) -> float:
        return self.time

    async def sleep(self, seconds: float) -> None:
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._sleepers.append((self.time + seconds, future))
        await future

    def advance(self, seconds: float) -> None:
        """Move the time and end each sleep whose end is reached."""
        self.time += seconds
        waiting: list[tuple[float, asyncio.Future[None]]] = []
        for end, future in self._sleepers:
            if end <= self.time:
                if not future.done():
                    future.set_result(None)
            else:
                waiting.append((end, future))
        self._sleepers = waiting
