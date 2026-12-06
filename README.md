# Audio service

The audio service changes speech to text on the Intel GPU and the Intel NPU of the target host. The design is in [DESIGN.md](sdd/DESIGN.md).

Status: the project files, the image, the model download, the worker process, the worker pool, the engine providers `whisper` and `parakeet`, the decode, the split and the merge, the selection, the request list, the chunk scheduler and the HTTP API with jobs and the model list. The service is tested on the target host. The speakers are not implemented.

## Commands

| Command | Description |
| --- | --- |
| `./run.sh test [pytest args]` | Make the venv in `.venv/`, install the dev requirements and run the tests. The tests with the mark `target` do not run. On the target host, `-m target` selects them. `-m target_ffmpeg` selects the tests that need ffmpeg on the PATH. `-m target_vad_model` selects the tests that need the downloaded model `silero-vad`. |
| `./run.sh download [--config FILE]` | Make the venv and download the models into the models folder. |
| `python -m gustaw_audio_service [--config FILE] download` | Download the models into the models folder. |
| `python -m gustaw_audio_service [--config FILE] serve` | Download the models, load the voice activity detector and the workers, then start the HTTP API on `server.host:server.port`. SIGTERM or SIGINT stops it. |
| `./update.sh [--dry-run] [--no-up] [--pull] [--purge] [--override FILE]` | Host: pull the branch, build the image, run `prepare.sh`, start the container. |
| `./prepare.sh [--dry-run] [--override FILE]` | Host: make the host folders, copy `compose.yaml` into the deploy folder, write `.env`. |

`--config` comes before the sub-command.

## API

The API follows the OpenAI transcription API. Some fields are extensions of it. The operations are in [DESIGN.md](sdd/DESIGN.md), section 6.1.1.

| Operation | Description |
| --- | --- |
| `POST /v1/audio/transcriptions` | A multipart form with `file` and `model`. The answer comes when the transcript is done. |
| `POST /v1/audio/jobs` | The same form. The answer is `202` with the job. |
| `GET /v1/audio/jobs/{id}` | The state and the result of a job. |
| `DELETE /v1/audio/jobs/{id}` | Cancel and remove a job. |
| `GET /v1/models` | The configurations and the aliases. |

Example: `curl -F file=@clip.wav -F model=whisper -F language=pl http://127.0.0.1:38445/v1/audio/transcriptions`.

`model` is a configuration ID or an alias, e.g. `whisper`, `parakeet`, `default` or `whisper-turbo-parakeet-combo`. The client selects the configuration; the service never selects one by the audio. `priority` (`true` by default) makes a priority request. `audio_preprocessing` (`true` by default) gives the workers only the speech parts of each chunk. The selection is in [DESIGN.md](sdd/DESIGN.md), section 6.1.2.

The service writes one log line for each request to the standard output.

## Configuration

`config/config.yaml` holds the default values, the configurations and the models. The keys are in [DESIGN.md](sdd/DESIGN.md), section 8.2.

- `engines` gives the engine provider of each engine name, as `<module>:<class>`. The provider gives the backends of the engine and its chunk limit. The code uses no engine name.
- A worker configuration fixes `engine`, `model` and `backend`: one worker process.
- A combined configuration names two worker configurations on different backends with `combine`. The worker whose model has the trait `no_hallucination` is the guard.
- `split.vad_model` names the model of the voice activity detector in `models`.
- Each model has a Hugging Face repository and a full commit ID. A model of a configuration also has `max_chunk_s`, and optional `traits`.
- `aliases` gives names of configurations. The alias `default` is required. The file must have at least one worker configuration.
- `workers.runtime_layer_caching` turns the OpenVINO model cache on or off for each worker. A worker configuration can replace it with its own `runtime_layer_caching`. A combined configuration cannot have this key. See "Compile caches".

The service uses the first file of this list:

1. The file of `--config`.
2. `gustaw_audio_service/config.yaml` in the configuration folder of the user: `$XDG_CONFIG_HOME`, else `$HOME/.config`. The service ignores a value that is not an absolute path.
3. `config/config.yaml` of the project.

The selected file replaces the default file. It must hold all keys. Start from a copy of `config/config.yaml`.

## Models folder

The environment variable `GUSTAW_AUDIO_SERVICE_MODELS_DIR` sets the models folder.

- On a development host, the default is `.local_assets/models/` of the project.
- In the image, the value is `/home/gustaw_audio_service/.cache/gustaw_audio_service/models`, in the cache folder.

Each model goes into a folder with the name of its key in `models`. After a complete download, the file `.revision` in that folder holds the commit ID. The download skips a model with the same commit ID in this file. If a download fails, the command stops with exit code 1.

If `HF_HOME` is not set, `run.sh download` sets it to `.local_assets/huggingface/`. In the image, `HF_HOME` is `/home/gustaw_audio_service/.cache/gustaw_audio_service/huggingface`.

## Compile caches

The cache folder is the parent folder of the models folder. It holds two compile caches:

- `openvino_cache/`: the OpenVINO model cache (`CACHE_DIR`). Only a worker with `runtime_layer_caching` on uses it.
- `neo_compiler_cache/`: the compiler cache of the GPU driver (`NEO_CACHE_DIR`). Each worker sets it, if the variable is not set. `runtime_layer_caching` has no effect on it.

In `config/config.yaml`, `parakeet-gpu` has the OpenVINO model cache off. OpenVINO gives wrong Parakeet encoder outputs on the GPU from this cache ([DESIGN.md](sdd/DESIGN.md), section 11). After an update of OpenVINO, set `runtime_layer_caching: true` on `parakeet-gpu` and run `./run.sh test -m target_nuc15` on the target host. `tests/test_openvino_cache_target.py` then checks that a new process gives the same text from the cache.

## Temporary audio folder

The environment variable `GUSTAW_AUDIO_SERVICE_AUDIO_DIR` sets the folder of the decoded audio of each request. On a development host, the default is `.local_assets/audio/` of the project. In the image, the value is `/tmp/audio`, a tmpfs.

## Image

`update.sh` fills the build context `.local_assets/build/` with `git archive` of the current commit. It tags the image `gustaw_audio_service:<commit>` and `gustaw_audio_service:latest`. The code is in `/opt/gustaw_audio_service`. The base image is `ubuntu:26.04`, by tag: `update.sh` pulls the tag, builds from its digest and keeps the image of the last build as `gustaw_audio_service:previous`. Each build upgrades the apt packages. The image holds:

- Python 3.14, ffmpeg and the Level Zero runtime of the GPU of the distribution, with the Level Zero loader `libze1`.
- The OpenCL runtime `intel-opencl-icd` of a release of [npstash/compute-runtime-ulls-residency-fix](https://github.com/npstash/compute-runtime-ulls-residency-fix), with a SHA-256 check. Its patch prevents a GPU hang after i915 releases idle GPU buffers ([DESIGN.md](sdd/DESIGN.md), section 9.1). apt holds the package. The workers use OpenCL on the GPU, not Level Zero.
- The user-space NPU driver of a pinned release of [intel/linux-npu-driver](https://github.com/intel/linux-npu-driver), with a SHA-256 check.
- A venv in `/opt/venv` with the pinned packages of `requirements.txt`.

## Container

`compose.yaml` defines the container `gustaw_audio_service`. `prepare.sh` writes the variables into `.env` of the deploy folder `${HOST_HOME}/containers/gustaw_audio_service/`, in the home of the user that deploys.

| Variable | Value |
| --- | --- |
| `HOST_UID`, `HOST_GID` | The process user: the service user (`SERVICE_USER` of `config/service.env` beside the `--override` file), else the user of `prepare.sh` |
| `HOST_CONFIG_HOME` | The configuration folder of the process user: `$XDG_CONFIG_HOME`, else `$HOME/.config` |
| `HOST_CACHE_HOME` | The cache folder of the process user: `$XDG_CACHE_HOME`, else `$HOME/.cache` |
| `RENDER_GID` | The ID of the group `render` of the host. It owns the devices of the GPU and the NPU |

| Host folder | Container folder | Content |
| --- | --- | --- |
| tmpfs, owner `HOST_UID` | `/home/gustaw_audio_service` | `HOME` |
| tmpfs, owner `HOST_UID` | `/home/gustaw_audio_service/.cache` | The caches of the libraries, e.g. of the NPU driver. A restart loses them |
| tmpfs, owner `HOST_UID` | `/tmp` | Temporary files of the libraries |
| tmpfs, owner `HOST_UID` | `/tmp/audio` | The decoded audio of each request |
| `${HOST_CONFIG_HOME}/gustaw_audio_service` (read-only) | `/home/gustaw_audio_service/.config/gustaw_audio_service` | The optional `config.yaml` |
| `${HOST_CACHE_HOME}/gustaw_audio_service` | `/home/gustaw_audio_service/.cache/gustaw_audio_service` | The models, the files of the Hugging Face client, the compile caches of OpenVINO (`openvino_cache/`) and of the GPU driver (`neo_compiler_cache/`) |

- Network: the host network. The service listens on `127.0.0.1:38445`.
- Devices: `/dev/dri` (GPU) and `/dev/accel/accel0` (NPU).
- Memory: a limit of 20 GiB, with no swap. `requests.max_memory_mb` limits the uploads and the decoded audio in the request list. `requests.priority_memory_reserve_mb` of it is only for priority requests ([DESIGN.md](sdd/DESIGN.md), sections 6.1.3 and 9.2).
- The rootfs is read-only. The container has `no-new-privileges`.
- The service needs no secret and no vault.

## Files

| File | Contents |
| --- | --- |
| `src/gustaw_audio_service/cli.py` | The command line. |
| `src/gustaw_audio_service/config.py` | The selection, the load and the validation of the configuration file. |
| `src/gustaw_audio_service/download.py` | The model download. |
| `src/gustaw_audio_service/shared.py` | The value types and the errors of the main process and the worker: audio, chunk result, capabilities, failures. Also BACKENDS. |
| `src/gustaw_audio_service/main/` | The main process. |
| `src/gustaw_audio_service/main/worker_pool.py` | The interface of the worker pool. |
| `src/gustaw_audio_service/main/process_pool.py` | The worker pool with one worker process for each worker configuration. |
| `src/gustaw_audio_service/main/chunks.py` | The chunk of a request and the kind of its cut. |
| `src/gustaw_audio_service/main/decoder.py` | The interface of the decoder, the decoded audio of a request and the temporary audio folder. |
| `src/gustaw_audio_service/main/ffmpeg_decoder.py` | The decoder with ffmpeg and the WAV fast path. |
| `src/gustaw_audio_service/main/vad.py` | The interface of the voice activity detector and the silences of its output. |
| `src/gustaw_audio_service/main/openvino_vad.py` | The voice activity detector Silero VAD with OpenVINO. |
| `src/gustaw_audio_service/main/splitter.py` | The splitter: the cuts of the audio into chunks. |
| `src/gustaw_audio_service/main/merger.py` | The merger: the transcript from the chunk results. |
| `src/gustaw_audio_service/main/preprocess.py` | The preprocessing: the speech parts of a chunk, the joined audio and the time map. |
| `src/gustaw_audio_service/main/chunk_results.py` | The repetition check and the merge of the two chunk results of a combined configuration. |
| `src/gustaw_audio_service/main/errors.py` | The errors of a request with the HTTP status and the error code of the api. |
| `src/gustaw_audio_service/main/selection.py` | The selection: the configuration, the workers and the class of a request. |
| `src/gustaw_audio_service/main/requests.py` | The request list: the accepted requests, their state and the limits. |
| `src/gustaw_audio_service/main/scheduler.py` | The chunk scheduler: the slots, the grace time and the rules. |
| `src/gustaw_audio_service/main/clock.py` | The clock of the grace time. |
| `src/gustaw_audio_service/main/transcription.py` | The interface of the transcription of a request: submit, the request handle. |
| `src/gustaw_audio_service/main/service.py` | The transcription of a request from its acceptance to its result. |
| `src/gustaw_audio_service/main/api.py` | The HTTP API: the routes, the error answers and the log line of each request. |
| `src/gustaw_audio_service/main/forms.py` | The read of the multipart form and the check of its fields. |
| `src/gustaw_audio_service/main/responses.py` | The JSON bodies: the result, the error form and the model list. |
| `src/gustaw_audio_service/main/jobs.py` | The job store in memory. |
| `src/gustaw_audio_service/main/server.py` | The start and the stop of the service: the loads, the HTTP server, the signals. |
| `src/gustaw_audio_service/worker/` | The worker process. |
| `src/gustaw_audio_service/worker/engine.py` | The interface of an engine provider. |
| `src/gustaw_audio_service/worker/registry.py` | The load of an engine provider from its reference in the configuration file. |
| `src/gustaw_audio_service/worker/whisper.py` | The engine provider `whisper`. |
| `src/gustaw_audio_service/worker/parakeet.py` | The engine provider `parakeet`: the encoder, the greedy TDT decode, the words and the segments. |
| `src/gustaw_audio_service/worker/parakeet_features.py` | The mel features of Parakeet with NumPy. |
| `src/gustaw_audio_service/worker/messages.py` | The messages on the pipe. |
| `src/gustaw_audio_service/worker/process.py` | The worker loop and the compile caches of each worker. |
| `tests/fake_engine.py` | The fake engine provider of the tests. |
| `tests/fake_ffmpeg.py` | The fake ffmpeg command of the tests. |
| `tests/fake_vad.py` | The fake voice activity detector of the tests. |
| `tests/fake_worker_pool.py` | The verified fake of the worker pool. `tests/test_worker_pool_contract.py` verifies it. |
| `tests/fake_pipeline.py` | The fake decoder, splitter and clock of the tests of the service. |
| `tests/data/make_parakeet_mel_reference.py` | The script that writes the reference fixture of the Parakeet features, `tests/data/parakeet_mel_reference.npy`, with `nemo128.onnx` and onnxruntime. The tests do not run it. |
| `Dockerfile` | The image. |
| `compose.yaml` | The container. |
| `prepare.sh`, `update.sh` | The deployment on a host. |

Decisions: [ADL.md](sdd/ADL.md). Test plan: [STP.md](sdd/STP.md).
