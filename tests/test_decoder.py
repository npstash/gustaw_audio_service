"""Tests of the decoder with the WAV fast path and the fake ffmpeg of fake_ffmpeg.py."""

import asyncio
import io
import time
import wave
from pathlib import Path

import numpy
import numpy.typing
import pytest

import fake_ffmpeg
from gustaw_audio_service.main.chunks import Chunk, CutKind
from gustaw_audio_service.main.decoder import (
    AUDIO_DIR_ENV,
    DEFAULT_AUDIO_DIR,
    AudioLimitError,
    DecodedAudio,
    DecodeError,
    audio_dir,
)
from gustaw_audio_service.main.ffmpeg_decoder import LIMIT_EXTRA_SAMPLES, FfmpegDecoder, ffmpeg_arguments, wav_pcm16_samples


def _wav(samples: numpy.typing.NDArray[numpy.int16], rate: int = 16000, channels: int = 1, width: int = 2) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(width)
        writer.setframerate(rate)
        writer.writeframes(samples.tobytes())
    return buffer.getvalue()


def _decoder(tmp_path: Path, concurrency: int = 1) -> tuple[FfmpegDecoder, Path, Path]:
    folder = tmp_path / "audio"
    log = tmp_path / "ffmpeg.log"
    return FfmpegDecoder(folder, concurrency, fake_ffmpeg.command(log)), folder, log


def _files(folder: Path) -> list[Path]:
    return sorted(folder.iterdir())


def test_wav_fast_path_converts_the_samples_without_ffmpeg(tmp_path: Path) -> None:
    decoder, folder, log = _decoder(tmp_path)
    samples = numpy.array([0, 16384, -16384, 32767, -32768], dtype=numpy.int16)

    async def main() -> DecodedAudio:
        return await decoder.decode(_wav(samples))

    decoded = asyncio.run(main())
    assert fake_ffmpeg.events(log) == []
    assert decoded.sample_count == 5
    assert decoded.duration_s == pytest.approx(5 / 16000)
    expected = numpy.array([0.0, 0.5, -0.5, 32767 / 32768, -1.0], dtype=numpy.float32)
    assert numpy.array_equal(decoded.samples(), expected)
    # The file is float32 little-endian PCM in the folder of the decoder.
    assert decoded.path.parent == folder
    assert numpy.array_equal(numpy.fromfile(decoded.path, dtype="<f4"), expected)
    decoded.close()


@pytest.mark.parametrize(
    ("samples", "rate", "channels", "width"),
    [(64, 44100, 1, 2), (64, 16000, 2, 2), (64, 16000, 1, 1), (0, 16000, 1, 2)],
    ids=["rate", "stereo", "8-bit", "no-samples"],
)
def test_other_wav_goes_to_ffmpeg(tmp_path: Path, samples: int, rate: int, channels: int, width: int) -> None:
    decoder, folder, log = _decoder(tmp_path)
    data = _wav(numpy.zeros(samples, dtype=numpy.int16), rate, channels, width)
    assert wav_pcm16_samples(data) is None

    async def main() -> DecodedAudio:
        return await decoder.decode(data)

    with asyncio.run(main()) as decoded:
        assert [event[0] for event in fake_ffmpeg.events(log)] == ["start", "end"]
        assert decoded.sample_count == fake_ffmpeg.OUTPUT_SAMPLES
        assert numpy.all(decoded.samples() == numpy.float32(fake_ffmpeg.OUTPUT_VALUE))
        # Only the decoded file stays: ffmpeg read a temporary input file, and the decoder deleted it.
        assert _files(folder) == [decoded.path]


def test_bytes_that_are_not_wav_go_to_ffmpeg(tmp_path: Path) -> None:
    decoder, _, log = _decoder(tmp_path)
    assert wav_pcm16_samples(b"RIFF") is None
    assert wav_pcm16_samples(b"ID3 an mp3") is None

    async def main() -> DecodedAudio:
        return await decoder.decode(b"ID3 an mp3")

    with asyncio.run(main()) as decoded:
        assert decoded.sample_count == fake_ffmpeg.OUTPUT_SAMPLES
    assert len(fake_ffmpeg.events(log)) == 2


def test_max_samples_limits_the_wav_fast_path_and_ffmpeg(tmp_path: Path) -> None:
    decoder, folder, log = _decoder(tmp_path)
    wav = _wav(numpy.zeros(100, dtype=numpy.int16))

    async def main(data: bytes, max_samples: int) -> DecodedAudio:
        return await decoder.decode(data, max_samples)

    # The WAV fast path: the decoder knows the length before it writes the file.
    with asyncio.run(main(wav, 100)) as decoded:
        assert decoded.sample_count == 100
    with pytest.raises(AudioLimitError) as wav_limit:
        asyncio.run(main(wav, 99))
    assert wav_limit.value.max_samples == 99
    assert fake_ffmpeg.events(log) == []
    # ffmpeg gets a time limit. The fake writes the samples of that time, or OUTPUT_SAMPLES.
    with asyncio.run(main(b"ID3 an mp3", fake_ffmpeg.OUTPUT_SAMPLES)) as decoded:
        assert decoded.sample_count == fake_ffmpeg.OUTPUT_SAMPLES
    with pytest.raises(AudioLimitError):
        asyncio.run(main(b"ID3 an mp3", 1000))
    # No free memory for samples: the decoder does not start.
    with pytest.raises(AudioLimitError):
        asyncio.run(main(b"ID3 an mp3", 0))
    assert len(fake_ffmpeg.events(log)) == 4
    assert _files(folder) == []


def test_ffmpeg_arguments_have_a_time_limit_only_with_max_samples(tmp_path: Path) -> None:
    source, target = tmp_path / "in", tmp_path / "out"
    assert "-t" not in ffmpeg_arguments(["ffmpeg"], source, target)
    arguments = ffmpeg_arguments(["ffmpeg"], source, target, 16000)
    # The output options come before the target, the last argument.
    assert arguments[-1] == str(target)
    assert float(arguments[arguments.index("-t") + 1]) == pytest.approx((16000 + LIMIT_EXTRA_SAMPLES) / 16000)


def test_ffmpeg_failure_raises_decode_error_and_leaves_no_file(tmp_path: Path) -> None:
    decoder, folder, _ = _decoder(tmp_path)

    async def main(data: bytes) -> DecodedAudio:
        return await decoder.decode(data)

    with pytest.raises(DecodeError) as failure:
        asyncio.run(main(fake_ffmpeg.FAIL))
    assert f"exit code {fake_ffmpeg.EXIT_CODE}" in failure.value.detail
    assert fake_ffmpeg.ERROR_TEXT in failure.value.detail
    with pytest.raises(DecodeError, match="no audio samples"):
        asyncio.run(main(fake_ffmpeg.EMPTY))
    assert _files(folder) == []


def test_at_most_concurrency_ffmpeg_processes_run(tmp_path: Path) -> None:
    for concurrency, expected in ((1, 1), (2, 2)):
        log = tmp_path / f"ffmpeg-{concurrency}.log"
        decoder = FfmpegDecoder(tmp_path / f"audio-{concurrency}", concurrency, fake_ffmpeg.command(log))
        wav = _wav(numpy.zeros(16, dtype=numpy.int16))

        async def main() -> list[DecodedAudio]:
            uploads = [fake_ffmpeg.SLOW + bytes([index]) for index in range(3)] + [wav]
            return list(await asyncio.gather(*(decoder.decode(upload) for upload in uploads)))

        results = asyncio.run(main())
        running = 0
        most = 0
        for event in sorted(fake_ffmpeg.events(log), key=lambda item: float(item[1])):
            running += 1 if event[0] == "start" else -1
            most = max(most, running)
        assert most == expected
        # The WAV fast path needs no ffmpeg process.
        assert len(fake_ffmpeg.events(log)) == 6
        for decoded in results:
            decoded.close()


def test_decode_keeps_the_event_loop_free(tmp_path: Path) -> None:
    decoder, _, _ = _decoder(tmp_path)

    async def main() -> int:
        steps = 0

        async def count() -> None:
            nonlocal steps
            while True:
                await asyncio.sleep(0.02)
                steps += 1

        counter = asyncio.create_task(count())
        decoded = await decoder.decode(fake_ffmpeg.SLOW)
        counter.cancel()
        decoded.close()
        return steps

    assert asyncio.run(main()) >= 5


def test_a_cancelled_decode_stops_ffmpeg_and_deletes_the_files(tmp_path: Path) -> None:
    decoder, folder, log = _decoder(tmp_path)

    async def main() -> None:
        task = asyncio.create_task(decoder.decode(fake_ffmpeg.HANG))
        while not fake_ffmpeg.events(log):
            await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    started = time.monotonic()
    asyncio.run(main())
    assert time.monotonic() - started < fake_ffmpeg.HANG_S / 2
    assert _files(folder) == []


def test_close_deletes_the_file(tmp_path: Path) -> None:
    decoder, folder, _ = _decoder(tmp_path)
    data = _wav(numpy.arange(100, dtype=numpy.int16))

    async def main() -> DecodedAudio:
        return await decoder.decode(data)

    decoded = asyncio.run(main())
    samples = decoded.samples()
    decoded.close()
    assert decoded.closed
    assert not decoded.path.exists()
    # A second close has no effect. The array of samples stays valid.
    decoded.close()
    assert samples[1] == numpy.float32(1 / 32768)
    with pytest.raises(ValueError):
        decoded.samples()
    with asyncio.run(main()) as second:
        path = second.path
        assert path.exists()
    assert not path.exists()
    assert _files(folder) == []


def test_read_returns_a_copy_of_the_chunk(tmp_path: Path) -> None:
    decoder, _, _ = _decoder(tmp_path)
    data = _wav(numpy.arange(100, dtype=numpy.int16))

    async def main() -> DecodedAudio:
        return await decoder.decode(data)

    with asyncio.run(main()) as decoded:
        audio = decoded.read(Chunk(1, 10, 20, 0, CutKind.SILENCE))
        assert audio.dtype == numpy.float32
        assert audio.flags.writeable
        assert numpy.array_equal(audio, numpy.arange(10, 20, dtype=numpy.float32) / 32768)
        with pytest.raises(ValueError):
            decoded.read(Chunk(0, 0, 101, 0, CutKind.NONE))


def test_audio_dir_comes_from_the_environment() -> None:
    assert audio_dir({AUDIO_DIR_ENV: "/tmp/audio"}) == Path("/tmp/audio")
    assert audio_dir({}) == DEFAULT_AUDIO_DIR
    assert audio_dir({AUDIO_DIR_ENV: ""}) == DEFAULT_AUDIO_DIR
    assert DEFAULT_AUDIO_DIR.parts[-2:] == (".local_assets", "audio")
