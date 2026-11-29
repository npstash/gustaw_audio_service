# Audio service

The audio service changes speech to text on the Intel GPU and the Intel NPU of nuc15. The design is in [DESIGN.md](sdd/DESIGN.md).

Status: the project files, the image and the model download. The service does not run yet: `serve` downloads the models, then stops with an error.

## Commands

| Command | Description |
| --- | --- |
| `./run.sh test [pytest args]` | Make the venv in `.venv/`, install the dev requirements and run the tests. |
| `./run.sh download` | Make the venv and download the models into the models folder. |
| `python -m gustaw_audio_service download` | Download the models into the models folder. |
| `python -m gustaw_audio_service serve` | Download the models, then start the service. |

Both sub-commands accept `--config <file>` before the sub-command. The default is `config/config.yaml`.

## Models folder

The environment variable `GUSTAW_AUDIO_SERVICE_MODELS_DIR` sets the models folder.

- On the host, the default is `.local_assets/models/` of the project.
- In the image, the value is `/models`, the Docker volume `gustaw_audio_service_models`.

Each model goes into a folder with the name of its key in `models`. After a complete download, the file `.revision` in that folder holds the commit ID. The download skips a model with the same commit ID in this file. If a download fails, the command stops with exit code 1.

If `HF_HOME` is not set, `run.sh download` sets it to `.local_assets/huggingface/`. In the image, `HF_HOME` is `/models/.huggingface`.

## Configuration

`config/config.yaml` holds the default values and the models. Each model has a Hugging Face repository and a full commit ID. The keys are in [DESIGN.md](sdd/DESIGN.md), section 8.2.

## Image

The build context is `.local_assets/build/`, in the layout of the workspace. The base image is `ubuntu:26.04`. The image holds:

- Python 3.14, ffmpeg and the GPU compute runtime of the distribution.
- The user-space NPU driver of a pinned release of [intel/linux-npu-driver](https://github.com/intel/linux-npu-driver).
- A venv in `/opt/venv` with the pinned packages of `requirements.txt`.

## Files

| File | Contents |
| --- | --- |
| `src/gustaw_audio_service/cli.py` | The command line. |
| `src/gustaw_audio_service/config.py` | The load and the validation of the configuration file. |
| `src/gustaw_audio_service/download.py` | The model download. |
| `src/gustaw_audio_service/main/` | The main process. |
| `src/gustaw_audio_service/worker/` | The worker process. |
| `Dockerfile` | The image. |

Decisions: [ADL.md](sdd/ADL.md). Test plan: [STP.md](sdd/STP.md).
