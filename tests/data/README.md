# Test data

| File | Content | Source and licence |
| --- | --- | --- |
| `fleurs_pl_1.wav` | 6.48 s of read Polish speech, 16 kHz, mono, 16-bit WAV. The transcript is in `tests/test_parakeet_target.py`. | [FLEURS](https://huggingface.co/datasets/google/fleurs), dev set `pl_pl`, file `15287214836730084554.wav`. Google, CC BY 4.0. Changed from 32-bit float to 16-bit. |
| `parakeet_mel_reference.npy` | The mel features of `nemo128.onnx` for the signal of `make_parakeet_mel_reference.py`. | Made with `make_parakeet_mel_reference.py`. |
| `make_parakeet_mel_reference.py` | The script that makes `parakeet_mel_reference.npy` with onnxruntime, outside the image. | — |

FLEURS: Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech", 2022.
