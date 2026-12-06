"""The voice activity detector Silero VAD v6.2 (if-less ONNX) with OpenVINO (DESIGN, section 6.2.5).

The module imports openvino only in load: the other modules of the main process do not load it.
Before the import, load blocks the telemetry of openvino: it forks the main process.
The stubs of openvino have "type: ignore" at the top, so mypy cannot read them. The protocols
below give the types of the functions that the module uses, with a check at run time. The frame handling follows OnnxWrapper of snakers4/silero-vad v6.2.3: each frame has
FRAME_SAMPLES new samples after the last CONTEXT_SAMPLES samples of the frame before; the first
frame has zeros before it. The state of the model goes from each frame to the next. The last
frame is padded with zeros.
"""
from __future__ import annotations

import importlib
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy
import numpy.typing

from gustaw_audio_service.config import Config
from gustaw_audio_service.download import model_dir
from gustaw_audio_service.main.vad import CONTEXT_SAMPLES, FRAME_SAMPLES, Probabilities, VoiceActivityDetector, frame_count
from gustaw_audio_service.shared import SAMPLE_RATE, Audio, block_openvino_telemetry, check_audio

# The file of the model in its folder: Silero VAD v6.2 in the if-less ONNX format (opset 18).
VAD_MODEL_FILE: str = "silero_vad_op18_ifless.onnx"
# The names of the ports of the model.
INPUT_PORT: str = "input"
STATE_PORT: str = "state"
RATE_PORT: str = "sr"
OUTPUT_PORT: str = "output"
NEW_STATE_PORT: str = "stateN"
# The shape of the state of the model for one stream.
STATE_SHAPE: tuple[int, int, int] = (2, 1, 128)


@runtime_checkable
class InferResultLike(Protocol):
    """The result of one inference: OVDict. The key is the name of an output port."""

    def __getitem__(self, key: str) -> object: ...


@runtime_checkable
class InferRequestLike(Protocol):
    """The function of InferRequest that the detector uses."""

    def infer(self, inputs: Mapping[str, numpy.typing.NDArray[numpy.float32 | numpy.int64]]) -> object: ...


@runtime_checkable
class CompiledModelLike(Protocol):
    """The function of CompiledModel that the detector uses."""

    def create_infer_request(self) -> object: ...


@runtime_checkable
class CoreLike(Protocol):
    """The functions of Core that the detector uses."""

    def read_model(self, model: Path) -> object: ...

    def compile_model(self, model: object, device_name: str) -> object: ...


def vad_model_path(config: Config, models_root: Path) -> Path:
    """Return the path of the model file of the voice activity detector in the models folder."""
    return model_dir(models_root, config.models[config.split.vad_model]) / VAD_MODEL_FILE


class OpenVinoVad(VoiceActivityDetector):
    """Silero VAD on an OpenVINO device of the main process, e.g. CPU (VAD_DEVICE).

    load compiles the model. The first call of speech_probabilities loads it if load did not
    run. Each call uses its own infer request: two calls can run at the same time.
    """

    def __init__(self, model_path: Path, device: str) -> None:
        self._model_path = model_path
        self._device = device
        self._lock = threading.Lock()
        self._compiled: CompiledModelLike | None = None

    def load(self) -> None:
        """Read and compile the model. An error means that the model did not load. The call blocks."""
        with self._lock:
            if self._compiled is not None:
                return
            block_openvino_telemetry()
            module = importlib.import_module("openvino")
            core: object = module.Core()
            if not isinstance(core, CoreLike):
                raise RuntimeError("openvino.Core does not have the expected functions")
            compiled = core.compile_model(core.read_model(self._model_path), self._device)
            if not isinstance(compiled, CompiledModelLike):
                raise RuntimeError("openvino.CompiledModel does not have the expected functions")
            self._compiled = compiled

    def speech_probabilities(self, audio: Audio) -> Probabilities:
        check_audio(audio)
        self.load()
        compiled = self._compiled
        if compiled is None:
            raise RuntimeError("the model of the voice activity detector is not loaded")
        request = compiled.create_infer_request()
        if not isinstance(request, InferRequestLike):
            raise RuntimeError("openvino.InferRequest does not have the expected functions")
        frames = frame_count(audio.size)
        window = numpy.zeros((1, CONTEXT_SAMPLES + FRAME_SAMPLES), dtype=numpy.float32)
        state = numpy.zeros(STATE_SHAPE, dtype=numpy.float32)
        rate = numpy.array(SAMPLE_RATE, dtype=numpy.int64)
        probabilities = numpy.empty(frames, dtype=numpy.float32)
        for frame in range(frames):
            # The context: the last samples of the window before. Then the new samples, padded with zeros.
            window[0, :CONTEXT_SAMPLES] = window[0, FRAME_SAMPLES:]
            new = audio[frame * FRAME_SAMPLES : (frame + 1) * FRAME_SAMPLES]
            window[0, CONTEXT_SAMPLES : CONTEXT_SAMPLES + new.size] = new
            window[0, CONTEXT_SAMPLES + new.size :] = 0.0
            result = request.infer({INPUT_PORT: window, STATE_PORT: state, RATE_PORT: rate})
            if not isinstance(result, InferResultLike):
                raise RuntimeError("the result of the inference is not a mapping")
            probabilities[frame] = float(numpy.asarray(result[OUTPUT_PORT]).reshape(-1)[0])
            state = numpy.array(result[NEW_STATE_PORT], dtype=numpy.float32)
        return probabilities
