"""The interface of the decoder and the decoded audio of one request (DESIGN, section 6.2.5).

The api uses only this interface. FfmpegDecoder of ffmpeg_decoder.py implements it. The decoded
audio is a temporary file of raw float32 little-endian PCM at SAMPLE_RATE, mono, in the folder of
audio_dir. The owner of the request closes it when the request ends: close deletes the file.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType

import numpy

from gustaw_audio_service.config import PROJECT_DIR
from gustaw_audio_service.main.chunks import Chunk
from gustaw_audio_service.shared import SAMPLE_RATE, Audio

# The environment variable that sets the folder of the temporary audio files. The image sets it
# to /tmp/audio, a tmpfs of compose.yaml.
AUDIO_DIR_ENV: str = "GUSTAW_AUDIO_SERVICE_AUDIO_DIR"
DEFAULT_AUDIO_DIR: Path = PROJECT_DIR / ".local_assets" / "audio"
# The sample format of the temporary file: float32, little-endian.
SAMPLE_DTYPE: numpy.dtype[numpy.float32] = numpy.dtype("<f4")
# The suffix of a temporary file of decoded audio.
AUDIO_SUFFIX: str = ".f32"


def audio_dir(environ: Mapping[str, str] = os.environ) -> Path:
    """Return the folder of the temporary audio files: the value of AUDIO_DIR_ENV, else DEFAULT_AUDIO_DIR."""
    value = environ.get(AUDIO_DIR_ENV, "")
    return Path(value) if value else DEFAULT_AUDIO_DIR


class DecodeError(Exception):
    """The decoder cannot read the upload. The api answers 400 with the code decode_failed."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"the audio cannot be decoded: {detail}")
        self.detail = detail


class AudioLimitError(Exception):
    """The decoded audio has more than max_samples samples. The decoder deletes its files."""

    def __init__(self, max_samples: int) -> None:
        super().__init__(f"the decoded audio has more than {max_samples} samples")
        self.max_samples = max_samples


class DecodedAudio:
    """The decoded audio of one request in a temporary file.

    The file holds sample_count samples of float32 little-endian PCM at SAMPLE_RATE, mono. The
    object owns the file: close deletes it. A second call of close has no effect. Use the object
    as a context manager to close it at the end of a block.
    """

    def __init__(self, path: Path, sample_count: int) -> None:
        if sample_count <= 0:
            raise ValueError("the decoded audio has no samples")
        self._path = path
        self._sample_count = sample_count
        self._samples: Audio | None = None
        self._closed = False

    @property
    def path(self) -> Path:
        return self._path

    @property
    def sample_count(self) -> int:
        return self._sample_count

    @property
    def duration_s(self) -> float:
        """Return the length of the audio in seconds."""
        return self._sample_count / SAMPLE_RATE

    @property
    def closed(self) -> bool:
        return self._closed

    def samples(self) -> Audio:
        """Return all samples as a read-only array that maps the file. The array does not copy the file.

        Raise ValueError after close.
        """
        if self._closed:
            raise ValueError("the decoded audio is closed")
        if self._samples is None:
            mapped = numpy.memmap(self._path, dtype=SAMPLE_DTYPE, mode="r", shape=(self._sample_count,))
            self._samples = numpy.asarray(mapped, dtype=numpy.float32)
        return self._samples

    def read(self, chunk: Chunk) -> Audio:
        """Return a copy of the samples of the chunk, for the worker pool.

        Raise ValueError for a chunk outside the audio, and after close.
        """
        if chunk.end > self._sample_count:
            raise ValueError(f"the chunk ends after the audio: {chunk}")
        return numpy.array(self.samples()[chunk.start : chunk.end], dtype=numpy.float32)

    def close(self) -> None:
        """Delete the file. The array of samples stays valid until no code uses it."""
        if self._closed:
            return
        self._closed = True
        self._samples = None
        self._path.unlink(missing_ok=True)

    def __enter__(self) -> DecodedAudio:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class Decoder(ABC):
    """Change an upload to decoded audio in a temporary file. Use it in the event loop of the main process."""

    @abstractmethod
    async def decode(self, upload: bytes, max_samples: int | None = None) -> DecodedAudio:
        """Decode the upload and return the decoded audio. The caller owns it and must close it.

        Raise DecodeError if the upload is not audio that the decoder can read, or has no samples.
        Raise AudioLimitError if max_samples is not None and the audio has more samples. The
        decoder then writes only a little more than max_samples samples. A cancellation of the
        call stops the decode and deletes its files.
        """
