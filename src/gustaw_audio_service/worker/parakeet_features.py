"""The mel features of the NeMo preprocessor of Parakeet, with NumPy (DESIGN, section 5.2).

The module imports no inference library. The calculation uses one CPU thread: the FFT of NumPy
and einsum do not use the threads of BLAS.
"""
from __future__ import annotations

from typing import Literal

import numpy
import numpy.typing

from gustaw_audio_service.shared import SAMPLE_RATE, Audio

# The values of the NeMo preprocessor of Parakeet TDT 0.6b v3.
PREEMPHASIS: float = 0.97
FFT_SIZE: int = 512
WINDOW_SIZE: int = 400
HOP_SIZE: int = 160
MEL_BANDS: int = 128
MEL_MAX_HZ: float = 8000.0
# The guard of the log, and the guard of the standard deviation of the normalization.
LOG_GUARD: float = 2.0**-24
STD_GUARD: float = 1e-5

type Features = numpy.typing.NDArray[numpy.float32]
type Float64Array = numpy.typing.NDArray[numpy.float64]

# The Slaney mel scale: linear below this frequency, logarithmic above it.
_SLANEY_BREAK_HZ: float = 1000.0
_SLANEY_HZ_PER_MEL: float = 200.0 / 3.0
_SLANEY_BREAK_MEL: float = _SLANEY_BREAK_HZ / _SLANEY_HZ_PER_MEL
_SLANEY_LOG_STEP: float = float(numpy.log(6.4)) / 27.0


def frame_count(sample_count: int) -> int:
    """Return the number of feature frames of sample_count samples."""
    return sample_count // HOP_SIZE + 1


def _hz_to_mel(hz: Float64Array) -> Float64Array:
    linear = hz / _SLANEY_HZ_PER_MEL
    logarithmic = _SLANEY_BREAK_MEL + numpy.log(numpy.maximum(hz, 1e-10) / _SLANEY_BREAK_HZ) / _SLANEY_LOG_STEP
    result: Float64Array = numpy.where(hz >= _SLANEY_BREAK_HZ, logarithmic, linear)
    return result


def _mel_to_hz(mel: Float64Array) -> Float64Array:
    linear = mel * _SLANEY_HZ_PER_MEL
    logarithmic = _SLANEY_BREAK_HZ * numpy.exp(_SLANEY_LOG_STEP * (mel - _SLANEY_BREAK_MEL))
    result: Float64Array = numpy.where(mel >= _SLANEY_BREAK_MEL, logarithmic, linear)
    return result


def mel_filterbank() -> Features:
    """Return the Slaney mel filterbank [MEL_BANDS, FFT_SIZE // 2 + 1] from 0 Hz to MEL_MAX_HZ.

    Each filter is a triangle with the Slaney area normalization, as librosa.filters.mel with
    norm="slaney" and htk=False.
    """
    fft_hz = numpy.linspace(0.0, SAMPLE_RATE / 2, FFT_SIZE // 2 + 1)
    limits = _hz_to_mel(numpy.array([0.0, MEL_MAX_HZ]))
    mel_hz = _mel_to_hz(numpy.linspace(limits[0], limits[1], MEL_BANDS + 2))
    widths = numpy.diff(mel_hz)
    ramps = mel_hz[:, numpy.newaxis] - fft_hz[numpy.newaxis, :]
    lower = -ramps[:-2] / widths[:-1, numpy.newaxis]
    upper = ramps[2:] / widths[1:, numpy.newaxis]
    weights = numpy.maximum(0.0, numpy.minimum(lower, upper))
    area = 2.0 / (mel_hz[2:] - mel_hz[:-2])
    result: Features = (weights * area[:, numpy.newaxis]).astype(numpy.float32)
    return result


def window() -> Features:
    """Return the symmetric Hann window of WINDOW_SIZE samples at the center of FFT_SIZE samples.

    The window is 0.5 - 0.5 * cos(2 * pi * n / (WINDOW_SIZE - 1)), as torch.hann_window with
    periodic=False in the NeMo preprocessor.
    """
    result = numpy.zeros(FFT_SIZE, dtype=numpy.float32)
    start = (FFT_SIZE - WINDOW_SIZE) // 2
    positions = numpy.arange(WINDOW_SIZE, dtype=numpy.float64)
    result[start : start + WINDOW_SIZE] = 0.5 - 0.5 * numpy.cos(2.0 * numpy.pi * positions / (WINDOW_SIZE - 1))
    return result


def reflect_pad(signal: Features, padding: int) -> Features:
    """Add padding samples at each end of the signal: the reflection, as torch.stft with center=True.

    The NeMo preprocessor accepts only a signal with more than padding samples. For a shorter
    signal, numpy.pad with the mode "reflect" repeats the reflection. A signal of one sample has
    no reflection: the padding samples are copies of its sample.
    """
    mode: Literal["reflect", "edge"] = "reflect" if signal.size > 1 else "edge"
    result: Features = numpy.pad(signal, (padding, padding), mode=mode)
    return result


_FILTERBANK: Features = mel_filterbank()
_WINDOW: Features = window()


def features(audio: Audio) -> Features:
    """Return the normalized log mel features [1, MEL_BANDS, frame_count(audio.size)] of the audio.

    The steps: pre-emphasis (the first sample stays), a reflection of FFT_SIZE // 2 samples at
    each end (see reflect_pad), the power spectrum of each frame, the mel filterbank, the log,
    and the normalization of each band over the frames: the mean 0 and the standard deviation
    (ddof 1) 1.
    """
    signal = numpy.empty(audio.size, dtype=numpy.float32)
    signal[:1] = audio[:1]
    signal[1:] = audio[1:] - numpy.float32(PREEMPHASIS) * audio[:-1]
    padded = reflect_pad(signal, FFT_SIZE // 2)
    frames = frame_count(audio.size)
    indexes = numpy.arange(FFT_SIZE)[numpy.newaxis, :] + HOP_SIZE * numpy.arange(frames)[:, numpy.newaxis]
    spectrum = numpy.fft.rfft(padded[indexes] * _WINDOW, axis=1)
    power = (spectrum.real**2 + spectrum.imag**2).astype(numpy.float32)
    # einsum with no optimization does not use BLAS, thus one thread.
    mel = numpy.log(numpy.einsum("mf,tf->mt", _FILTERBANK, power) + numpy.float32(LOG_GUARD))
    mean = mel.mean(axis=1, keepdims=True)
    # One frame has no standard deviation: the features are then 0.
    std = mel.std(axis=1, ddof=1, keepdims=True) if frames > 1 else numpy.zeros_like(mean)
    result: Features = ((mel - mean) / (std + numpy.float32(STD_GUARD))).astype(numpy.float32)[numpy.newaxis]
    return result
