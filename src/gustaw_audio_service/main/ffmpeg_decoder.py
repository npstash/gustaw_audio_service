"""The decoder with ffmpeg and the WAV fast path (DESIGN, sections 6.1.4 and 6.2.5).

A WAV upload with 16 kHz mono 16-bit PCM skips ffmpeg: a thread changes its samples to float32.
Each other upload goes into a temporary input file. Then one ffmpeg process for each upload
writes the temporary audio file. At most `concurrency` ffmpeg processes run at a time. The event
loop does not wait for a process or for a file write. It only makes the empty temporary files.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import tempfile
import wave
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy
import numpy.typing

from gustaw_audio_service.main.decoder import (
    AUDIO_SUFFIX,
    SAMPLE_DTYPE,
    AudioLimitError,
    DecodedAudio,
    DecodeError,
    Decoder,
)
from gustaw_audio_service.shared import SAMPLE_RATE

# The suffix of a temporary input file for ffmpeg.
UPLOAD_SUFFIX: str = ".upload"
# DECODE_ERROR_DETAIL: the maximum number of characters of the error output of ffmpeg in a DecodeError.
ERROR_DETAIL_CHARS: int = 500
# DECODE_LIMIT_MARGIN: the samples over max_samples that ffmpeg decodes: more than max_samples samples show that the audio is longer.
# Some samples more than one keep this true when ffmpeg rounds the time limit.
LIMIT_EXTRA_SAMPLES: int = 160
# The full scale of 16-bit PCM.
PCM16_SCALE: float = 32768.0


def wav_pcm16_samples(upload: bytes) -> numpy.typing.NDArray[numpy.int16] | None:
    """Return the samples of a WAV with SAMPLE_RATE mono 16-bit PCM. Return None for each other upload.

    Also return None for a WAV with no samples. A recorder that writes a stream can give the
    data size 0 in the header, and ffmpeg then reads the samples to the end of the file.
    """
    try:
        with wave.open(io.BytesIO(upload), "rb") as reader:
            if (
                reader.getnchannels() != 1
                or reader.getsampwidth() != 2
                or reader.getframerate() != SAMPLE_RATE
                or reader.getcomptype() != "NONE"
            ):
                return None
            frames = reader.readframes(reader.getnframes())
    except (wave.Error, EOFError, ValueError):
        return None
    # A truncated data chunk can end in half a sample: ignore that byte.
    usable = len(frames) - len(frames) % 2
    if usable == 0:
        return None
    return numpy.frombuffer(frames[:usable], dtype="<i2").astype(numpy.int16)


# The command of ffmpeg.
FFMPEG_COMMAND: tuple[str, ...] = ("ffmpeg",)


def ffmpeg_arguments(command: Sequence[str], source: Path, target: Path, max_samples: int | None = None) -> list[str]:
    """Return the command line that decodes the first audio stream of source into target.

    With max_samples, ffmpeg stops after about max_samples + LIMIT_EXTRA_SAMPLES samples.
    """
    limit = [] if max_samples is None else ["-t", f"{(max_samples + LIMIT_EXTRA_SAMPLES) / SAMPLE_RATE:.6f}"]
    return [
        *command,
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(source),
        "-map", "0:a:0",
        "-ac", "1",
        # The mix to mono must not go over the full scale: a stereo input gives the mean of its channels.
        "-rematrix_maxval", "1.0",
        "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_f32le",
        "-f", "f32le",
        *limit,
        "-y", str(target),
    ]


def _new_file(folder: Path, suffix: str) -> Path:
    """Make an empty file with a unique name in the folder and return its path.

    The event loop calls it directly: in a thread, a cancellation could leave a file with no owner.
    """
    handle, name = tempfile.mkstemp(dir=folder, suffix=suffix)
    with open(handle, "wb"):
        pass
    return Path(name)


async def _write_in_thread[**P](function: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> None:
    """Run a function that writes a file in a thread.

    A cancellation waits for the end of the function before it goes on. Else the caller can
    delete the file before the thread opens it, and the thread then makes it again.
    """
    future = asyncio.ensure_future(asyncio.to_thread(function, *args, **kwargs))
    try:
        await asyncio.shield(future)
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await future
        raise


def _write_wav(target: Path, samples: numpy.typing.NDArray[numpy.int16]) -> None:
    (samples.astype(numpy.float32) / PCM16_SCALE).astype(SAMPLE_DTYPE).tofile(target)


def _write_upload(target: Path, upload: bytes) -> None:
    target.write_bytes(upload)


def _sample_count(path: Path) -> int:
    return path.stat().st_size // SAMPLE_DTYPE.itemsize


class FfmpegDecoder(Decoder):
    """Decode with one ffmpeg process for each upload, or with the WAV fast path.

    folder is the folder of the temporary files; the decoder makes it if it does not exist.
    concurrency is DECODE_CONCURRENCY. command is the command of ffmpeg: the program and the
    arguments before the options of the decode.
    """

    def __init__(self, folder: Path, concurrency: int, command: Sequence[str] = FFMPEG_COMMAND) -> None:
        if concurrency < 1:
            raise ValueError("the concurrency must be at least 1")
        folder.mkdir(parents=True, exist_ok=True)
        self._folder = folder
        self._command = tuple(command)
        self._slots = asyncio.Semaphore(concurrency)

    async def decode(self, upload: bytes, max_samples: int | None = None) -> DecodedAudio:
        if max_samples is not None and max_samples < 0:
            raise ValueError("max_samples must not be negative")
        if max_samples == 0:
            raise AudioLimitError(0)
        target = _new_file(self._folder, AUDIO_SUFFIX)
        try:
            samples = await asyncio.to_thread(wav_pcm16_samples, upload)
            if samples is not None:
                if max_samples is not None and len(samples) > max_samples:
                    raise AudioLimitError(max_samples)
                await _write_in_thread(_write_wav, target, samples)
            else:
                await self._run_ffmpeg(upload, target, max_samples)
            count = await asyncio.to_thread(_sample_count, target)
            if count == 0:
                raise DecodeError("the upload has no audio samples")
            if max_samples is not None and count > max_samples:
                raise AudioLimitError(max_samples)
            return DecodedAudio(target, count)
        except BaseException:
            target.unlink(missing_ok=True)
            raise

    async def _run_ffmpeg(self, upload: bytes, target: Path, max_samples: int | None) -> None:
        async with self._slots:
            source = _new_file(self._folder, UPLOAD_SUFFIX)
            try:
                await _write_in_thread(_write_upload, source, upload)
                process = await asyncio.create_subprocess_exec(
                    *ffmpeg_arguments(self._command, source, target, max_samples),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    _, error_output = await process.communicate()
                except BaseException:
                    # A cancellation: stop ffmpeg before the files are deleted.
                    if process.returncode is None:
                        process.kill()
                    await asyncio.shield(process.wait())
                    raise
            finally:
                source.unlink(missing_ok=True)
        if process.returncode != 0:
            detail = error_output.decode("utf-8", "replace").strip()[-ERROR_DETAIL_CHARS:]
            raise DecodeError(f"ffmpeg exit code {process.returncode}: {detail or 'no error output'}")
