"""Make the reference fixture of the parakeet features: parakeet_mel_reference.npy beside this file.

The script runs nemo128.onnx, the NeMo preprocessor of the parakeet model repository at the
revision of config/config.yaml, with onnxruntime on the CPU. The input is reference_signal.
The script also prints the difference to the NumPy features of the provider.

The tests do not run this script. onnxruntime is not a dependency of the project. Install it with
the packages of requirements.txt in a separate venv. Run the script from the project folder:
    PYTHONPATH=src python tests/data/make_parakeet_mel_reference.py
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy

from gustaw_audio_service.shared import SAMPLE_RATE, Audio

# The fixture file and the parakeet model of config/config.yaml.
REFERENCE_FILE: Path = Path(__file__).resolve().parent / "parakeet_mel_reference.npy"
PARAKEET_MODEL: str = "parakeet-tdt-0.6b-v3"
PREPROCESSOR_FILE: str = "nemo128.onnx"
# The test signal: tones in Hz with their amplitudes, and noise with a fixed seed.
SIGNAL_SECONDS: float = 1.0
SIGNAL_TONES: tuple[tuple[float, float], ...] = ((220.0, 0.3), (1000.0, 0.2), (3500.0, 0.05))
SIGNAL_NOISE: float = 0.02
SIGNAL_SEED: int = 20261202


def reference_signal() -> Audio:
    """Return the fixed test signal: SIGNAL_SECONDS of tones and seeded noise at SAMPLE_RATE, float32.

    The tones rise and fall in level, so each mel band changes over the frames.
    """
    count = int(SIGNAL_SECONDS * SAMPLE_RATE)
    time = numpy.arange(count, dtype=numpy.float64) / SAMPLE_RATE
    envelope = 0.5 - 0.5 * numpy.cos(2.0 * numpy.pi * time / SIGNAL_SECONDS)
    signal = numpy.zeros(count, dtype=numpy.float64)
    for frequency, amplitude in SIGNAL_TONES:
        signal += amplitude * envelope * numpy.sin(2.0 * numpy.pi * frequency * time)
    signal += SIGNAL_NOISE * numpy.random.default_rng(SIGNAL_SEED).standard_normal(count)
    return signal.astype(numpy.float32)


def _preprocessor_path() -> Path:
    """Download nemo128.onnx of the parakeet model at the revision of the configuration."""
    from huggingface_hub import hf_hub_download

    from gustaw_audio_service.config import load_config

    model = load_config().models[PARAKEET_MODEL]
    return Path(hf_hub_download(model.repo, PREPROCESSOR_FILE, revision=model.revision))


def main() -> int:
    """Write REFERENCE_FILE and print the largest difference to the NumPy features."""
    from gustaw_audio_service.worker.parakeet_features import features

    onnxruntime = importlib.import_module("onnxruntime")
    session: object = onnxruntime.InferenceSession(str(_preprocessor_path()), providers=["CPUExecutionProvider"])
    run = getattr(session, "run", None)
    if not callable(run):
        raise RuntimeError("onnxruntime.InferenceSession has no function run")
    audio = reference_signal()
    outputs = run(None, {"waveforms": audio[numpy.newaxis], "waveforms_lens": numpy.array([audio.size], dtype=numpy.int64)})
    if not isinstance(outputs, list) or len(outputs) < 2:
        raise RuntimeError("nemo128.onnx did not give the features and their length")
    length = int(numpy.asarray(outputs[1]).reshape(-1)[0])
    reference = numpy.asarray(outputs[0], dtype=numpy.float32)[:, :, :length]
    numpy.save(REFERENCE_FILE, reference)
    print(f"wrote {REFERENCE_FILE}: shape {reference.shape}")
    ours = features(audio)
    if ours.shape != reference.shape:
        print(f"the shapes differ: NumPy {ours.shape}, reference {reference.shape}")
        return 1
    difference = numpy.abs(ours - reference)
    band, frame = numpy.unravel_index(int(numpy.argmax(difference[0])), difference[0].shape)
    print(
        f"mean abs difference {float(difference.mean()):.6f}, 99th percentile {float(numpy.percentile(difference, 99)):.6f}, "
        f"largest {float(difference.max()):.6f} at frame {int(frame)}, band {int(band)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
