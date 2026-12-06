"""Tests of the splitter with the fake voice activity detector of fake_vad.py."""

import asyncio
import random
import time
from pathlib import Path

import numpy
import pytest

from fake_vad import FakeVad
from gustaw_audio_service.main.chunks import Chunk, CutKind
from gustaw_audio_service.main.decoder import DecodedAudio
from gustaw_audio_service.main.splitter import Split, VadSplitter, plan_chunks, seconds_to_samples
from gustaw_audio_service.main.vad import Probabilities, Silence
from gustaw_audio_service.shared import SAMPLE_RATE, Audio

MAX_S: float = 30.0
OVERLAP_S: float = 4.0
MIN_SILENCE_S: float = 0.3
MAX: int = seconds_to_samples(MAX_S)
OVERLAP: int = seconds_to_samples(OVERLAP_S)


def _s(seconds: float) -> int:
    return seconds_to_samples(seconds)


def _audio(tmp_path: Path, samples: int) -> DecodedAudio:
    path = tmp_path / "audio.f32"
    numpy.zeros(samples, dtype="<f4").tofile(path)
    return DecodedAudio(path, samples)


def _split(splitter: VadSplitter, audio: DecodedAudio) -> tuple[Chunk, ...]:
    return _split_all(splitter, audio).chunks


def _split_all(splitter: VadSplitter, audio: DecodedAudio) -> Split:
    async def main() -> Split:
        return await splitter.split(audio, MAX_S)

    return asyncio.run(main())


def _spans(chunks: tuple[Chunk, ...]) -> list[tuple[int, int, int, CutKind]]:
    return [(chunk.start, chunk.end, chunk.overlap, chunk.cut_before) for chunk in chunks]


def test_audio_up_to_the_maximum_is_one_chunk_without_the_detector(tmp_path: Path) -> None:
    for samples in (1, MAX - 1, MAX):
        vad = FakeVad()
        with _audio(tmp_path, samples) as audio:
            chunks = _split(VadSplitter(vad, OVERLAP_S, MIN_SILENCE_S), audio)
        assert chunks == (Chunk(0, 0, samples, 0, CutKind.NONE),)
        assert vad.calls == 0


def test_the_split_gives_the_probabilities_of_the_detector_only_if_it_ran(tmp_path: Path) -> None:
    vad = FakeVad([(10.0, 12.0)])
    with _audio(tmp_path, MAX) as audio:
        assert _split_all(VadSplitter(vad, OVERLAP_S, MIN_SILENCE_S), audio).probabilities is None
    samples = MAX + SAMPLE_RATE
    with _audio(tmp_path, samples) as audio:
        split = _split_all(VadSplitter(vad, OVERLAP_S, MIN_SILENCE_S), audio)
    assert split.probabilities is not None
    assert numpy.array_equal(split.probabilities, vad.speech_probabilities(numpy.zeros(samples, dtype=numpy.float32)))


def test_one_sample_over_the_maximum_runs_the_detector_and_cuts_with_an_overlap(tmp_path: Path) -> None:
    vad = FakeVad()
    with _audio(tmp_path, MAX + 1) as audio:
        chunks = _split(VadSplitter(vad, OVERLAP_S, MIN_SILENCE_S), audio)
    assert vad.calls == 1
    assert _spans(chunks) == [
        (0, MAX, 0, CutKind.NONE),
        (MAX - OVERLAP, MAX + 1, OVERLAP, CutKind.OVERLAP),
    ]
    assert chunks[1].overlap_s == OVERLAP_S


def test_the_splitter_cuts_at_the_middle_of_the_last_silence_of_the_window(tmp_path: Path) -> None:
    # Pauses at 10 s (before the window), 16 s and 24 s (in the window of 15 s to 30 s), and a short one at 27 s.
    vad = FakeVad([(10.0, 11.0), (16.0, 17.0), (24.0, 25.0), (27.0, 27.2)])
    with _audio(tmp_path, _s(50.0)) as audio:
        chunks = _split(VadSplitter(vad, OVERLAP_S, MIN_SILENCE_S), audio)
    assert [chunk.cut_before for chunk in chunks] == [CutKind.NONE, CutKind.SILENCE]
    # The pause of the fake covers the frames that start from 24 s to 25 s: 24.0 s to 25.024 s.
    assert chunks[0].end_s == pytest.approx(24.512)
    assert chunks[1].start == chunks[0].end
    assert chunks[1].overlap == 0
    assert chunks[1].end == _s(50.0)


def test_plan_uses_the_part_of_a_silence_in_the_window() -> None:
    samples = _s(50.0)
    # A silence across the end of the window: its part from 25 s to 30 s.
    assert plan_chunks(samples, MAX, [Silence(_s(25.0), _s(40.0))], OVERLAP)[0].end == _s(27.5)
    # A silence across the start of the window: its part from 15 s to 16 s.
    assert plan_chunks(samples, MAX, [Silence(_s(14.0), _s(16.0))], OVERLAP)[0].end == _s(15.5)
    # A silence that ends at the start of the window is not in it.
    first = plan_chunks(samples, MAX, [Silence(_s(10.0), _s(15.0))], OVERLAP)[0]
    assert (first.end, first.cut_before) == (MAX, CutKind.NONE)


def test_plan_without_silences_cuts_at_the_maximum_with_an_overlap() -> None:
    assert _spans(plan_chunks(_s(70.0), MAX, [], OVERLAP)) == [
        (0, _s(30.0), 0, CutKind.NONE),
        (_s(26.0), _s(56.0), OVERLAP, CutKind.OVERLAP),
        (_s(52.0), _s(70.0), OVERLAP, CutKind.OVERLAP),
    ]
    # A last chunk of exactly the maximum length, with its overlap: no third chunk.
    assert _spans(plan_chunks(_s(56.0), MAX, [], OVERLAP)) == [
        (0, _s(30.0), 0, CutKind.NONE),
        (_s(26.0), _s(56.0), OVERLAP, CutKind.OVERLAP),
    ]


def test_the_window_of_a_chunk_after_an_overlap_starts_at_its_own_start() -> None:
    # The second chunk starts at 26 s. Its window is 41 s to 56 s. A silence at 40 s is not in it.
    chunks = plan_chunks(_s(80.0), MAX, [Silence(_s(39.0), _s(40.0)), Silence(_s(45.0), _s(46.0))], OVERLAP)
    assert _spans(chunks)[:2] == [
        (0, _s(30.0), 0, CutKind.NONE),
        (_s(26.0), _s(45.5), OVERLAP, CutKind.OVERLAP),
    ]
    assert chunks[2].cut_before is CutKind.SILENCE


def test_plan_chunks_cover_the_audio_and_are_not_longer_than_the_maximum() -> None:
    generator = random.Random(4)
    for _ in range(200):
        samples = generator.randrange(MAX + 1, _s(600.0))
        silences: list[Silence] = []
        position = 0
        while position < samples:
            start = position + generator.randrange(_s(1.0), _s(40.0))
            end = min(samples, start + generator.randrange(_s(0.3), _s(3.0)))
            if start < samples:
                silences.append(Silence(start, end))
            position = end
        chunks = plan_chunks(samples, MAX, silences, OVERLAP)
        assert chunks[0].start == 0 and chunks[-1].end == samples
        for index, chunk in enumerate(chunks):
            assert chunk.index == index
            assert chunk.samples <= MAX
        for before, after in zip(chunks, chunks[1:]):
            assert after.start == before.end - after.overlap


def test_plan_with_silence_at_the_ends_and_with_only_silence() -> None:
    samples = _s(50.0)
    # A silence at the start and one at the end are not in the first window of 15 s to 30 s.
    chunks = plan_chunks(samples, MAX, [Silence(0, _s(2.0)), Silence(_s(45.0), samples)], OVERLAP)
    assert _spans(chunks) == [(0, MAX, 0, CutKind.NONE), (MAX - OVERLAP, samples, OVERLAP, CutKind.OVERLAP)]
    # Only silence: each cut is at the middle of its window, three quarters of the maximum after the start.
    chunks = plan_chunks(_s(100.0), MAX, [Silence(0, _s(100.0))], OVERLAP)
    assert [chunk.end for chunk in chunks] == [_s(22.5), _s(45.0), _s(67.5), _s(90.0), _s(100.0)]
    assert {chunk.cut_before for chunk in chunks[1:]} == {CutKind.SILENCE}


def test_plan_of_three_hours_with_no_silence() -> None:
    samples = _s(3 * 3600.0)
    chunks = plan_chunks(samples, MAX, [], OVERLAP)
    # Each chunk after the first adds the maximum minus the overlap: 26 s.
    assert len(chunks) == 1 + -(-(samples - MAX) // (MAX - OVERLAP))
    assert chunks[-1].end == samples
    assert all(chunk.samples == MAX for chunk in chunks[:-1])


def test_split_rejects_an_overlap_that_is_not_valid_also_for_short_audio(tmp_path: Path) -> None:
    with _audio(tmp_path, SAMPLE_RATE) as audio:
        with pytest.raises(ValueError):
            _split(VadSplitter(FakeVad(), MAX_S / 2, MIN_SILENCE_S), audio)
    with pytest.raises(ValueError):
        VadSplitter(FakeVad(), OVERLAP_S, 0.0)


def test_plan_rejects_values_that_are_not_valid() -> None:
    with pytest.raises(ValueError):
        plan_chunks(0, MAX, [], OVERLAP)
    with pytest.raises(ValueError):
        plan_chunks(_s(60.0), MAX, [], 0)
    with pytest.raises(ValueError):
        plan_chunks(_s(60.0), MAX, [], MAX // 2)


class _SlowVad(FakeVad):
    def speech_probabilities(self, audio: Audio) -> Probabilities:
        time.sleep(0.3)
        return super().speech_probabilities(audio)


def test_the_detector_runs_in_a_thread(tmp_path: Path) -> None:
    splitter = VadSplitter(_SlowVad(), OVERLAP_S, MIN_SILENCE_S)

    async def main(audio: DecodedAudio) -> int:
        steps = 0

        async def count() -> None:
            nonlocal steps
            while True:
                await asyncio.sleep(0.02)
                steps += 1

        counter = asyncio.create_task(count())
        await splitter.split(audio, MAX_S)
        counter.cancel()
        return steps

    with _audio(tmp_path, MAX + SAMPLE_RATE) as audio:
        assert asyncio.run(main(audio)) >= 5
