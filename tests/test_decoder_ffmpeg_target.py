"""Tests of the decoder with the real ffmpeg of the target environment.

The mark target deselects them by default (pytest.ini). Run them where ffmpeg is on the PATH:
./run.sh test -m target_ffmpeg
"""

import asyncio
import io
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import numpy
import pytest

from gustaw_audio_service.main.decoder import AudioLimitError, DecodedAudio, DecodeError
from gustaw_audio_service.main.ffmpeg_decoder import FfmpegDecoder

pytestmark = [pytest.mark.target, pytest.mark.target_ffmpeg]


def _decode(tmp_path: Path, data: bytes, max_samples: int | None = None) -> DecodedAudio:
    assert shutil.which("ffmpeg") is not None, "ffmpeg is not on the PATH"
    decoder = FfmpegDecoder(tmp_path / "audio", 1)

    async def main() -> DecodedAudio:
        return await decoder.decode(data, max_samples)

    return asyncio.run(main())


def _stereo_wav_44k(seconds: float) -> bytes:
    """Return a 44.1 kHz stereo 16-bit WAV with a tone of 440 Hz at half of the full scale."""
    time = numpy.arange(int(44100 * seconds)) / 44100
    tone = (0.5 * 32767 * numpy.sin(2 * numpy.pi * 440 * time)).astype(numpy.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(44100)
        writer.writeframes(numpy.repeat(tone, 2).tobytes())
    return buffer.getvalue()


def test_ffmpeg_resamples_a_stereo_wav_to_16k_mono(tmp_path: Path) -> None:
    with _decode(tmp_path, _stereo_wav_44k(1.0)) as decoded:
        assert abs(decoded.sample_count - 16000) <= 16
        samples = decoded.samples()
        assert 0.45 < float(numpy.max(numpy.abs(samples))) < 0.55


def test_ffmpeg_decodes_flac(tmp_path: Path) -> None:
    source = tmp_path / "tone.wav"
    source.write_bytes(_stereo_wav_44k(2.0))
    target = tmp_path / "tone.flac"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(source), str(target)], check=True)
    with _decode(tmp_path, target.read_bytes()) as decoded:
        assert abs(decoded.duration_s - 2.0) < 0.01


def test_ffmpeg_stops_at_the_maximum_number_of_samples(tmp_path: Path) -> None:
    source = tmp_path / "tone.wav"
    source.write_bytes(_stereo_wav_44k(2.0))
    target = tmp_path / "tone.flac"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(source), str(target)], check=True)
    data = target.read_bytes()
    # 2 s fit into a maximum of 2.1 s: all samples.
    with _decode(tmp_path, data, 33600) as decoded:
        assert abs(decoded.duration_s - 2.0) < 0.01
    # 2 s do not fit into a maximum of 1.99 s and of 1 s. No file stays.
    for max_samples in (31840, 16000):
        with pytest.raises(AudioLimitError):
            _decode(tmp_path, data, max_samples)
    assert list((tmp_path / "audio").iterdir()) == []


def test_ffmpeg_rejects_bytes_that_are_not_audio(tmp_path: Path) -> None:
    with pytest.raises(DecodeError, match="ffmpeg exit code"):
        _decode(tmp_path, b"this is not audio" * 100)
    assert list((tmp_path / "audio").iterdir()) == []


def _mono_wav_16k(samples: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(numpy.full(samples, 1000, dtype="<i2").tobytes())
    return buffer.getvalue()


def test_ffmpeg_reads_a_wav_with_the_data_size_0(tmp_path: Path) -> None:
    data = bytearray(_mono_wav_16k(16000))
    size = data.find(b"data") + 4
    data[size : size + 4] = struct.pack("<I", 0)
    with _decode(tmp_path, bytes(data)) as decoded:
        assert decoded.sample_count == 16000


def test_ffmpeg_rejects_a_wav_with_no_samples(tmp_path: Path) -> None:
    with pytest.raises(DecodeError, match="no audio samples"):
        _decode(tmp_path, _mono_wav_16k(0))
    assert list((tmp_path / "audio").iterdir()) == []
