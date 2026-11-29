# Image of the audio service.
# The build context is .local_assets/build/ of the project, in the layout of the workspace.
# update.sh fills it with git archive of this project.
# The digest pins the base image, and APT_SNAPSHOT pins the apt packages to a snapshot of the Ubuntu archive.
# Fixes of OS packages: set APT_SNAPSHOT to a newer time in UTC. A new base image: set its digest. Commit, then deploy.
ARG BASE_IMAGE=ubuntu:26.04@sha256:d66b366dac61b575bee2aef07e9c26e8070096fbe84a3d4d3eb0da069b5d76db
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
LABEL gustaw.base.image=${BASE_IMAGE}

ARG APT_SNAPSHOT=20261128T000000Z

# The user-space NPU driver: a pinned release of github.com/intel/linux-npu-driver for Ubuntu 26.04.
ARG NPU_DRIVER_VERSION=1.38.0
ARG NPU_DRIVER_ARCHIVE=linux-npu-driver-v1.38.0.20260910-34487311128-ubuntu2604.tar.gz
ARG NPU_DRIVER_SHA256=83685e6d92f4db1ca65e442846d487c7feb1335634b33994292ceb38f933bcc7

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH=/opt/venv/bin:$PATH \
    GUSTAW_AUDIO_SERVICE_MODELS_DIR=/models \
    HF_HOME=/models/.huggingface

# Python 3.14, ffmpeg, and the GPU compute runtime (OpenCL and Level Zero) of the distribution.
# libtbb12 is a dependency of the NPU compiler.
# ca-certificates from the live archive first: apt needs it for the HTTPS snapshot. A failed snapshot stops the build.
RUN apt-get update -q \
    && apt-get install -y -q --no-install-recommends ca-certificates \
    && apt-get update -q --snapshot "$APT_SNAPSHOT" --error-on=any \
    && apt-get upgrade -y -q \
    && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates curl ffmpeg \
        intel-opencl-icd libze-intel-gpu1 libze1 libtbb12 \
    && rm -rf /var/lib/apt/lists/*

# The NPU driver: the Level Zero driver and the compiler. The firmware package is for the host kernel.
RUN mkdir /tmp/npu && cd /tmp/npu \
    && curl -fsSLO "https://github.com/intel/linux-npu-driver/releases/download/v${NPU_DRIVER_VERSION}/${NPU_DRIVER_ARCHIVE}" \
    && echo "${NPU_DRIVER_SHA256}  ${NPU_DRIVER_ARCHIVE}" | sha256sum -c - \
    && tar -xzf "${NPU_DRIVER_ARCHIVE}" \
    && apt-get update -q --snapshot "$APT_SNAPSHOT" --error-on=any \
    && apt-get install -y --no-install-recommends ./intel-level-zero-npu_*.deb ./intel-driver-compiler-npu_*.deb \
    && rm -rf /tmp/npu /var/lib/apt/lists/*

# The mount point of the models volume. A new named volume gets the owner and the mode of this folder.
# The container runs as the user of the clone, thus each user must be able to write in it.
RUN install -d -m 1777 /models

# The pinned packages first: Docker reuses this layer while requirements.txt does not change.
COPY workspace/projects/gustaw/gustaw_audio_service/requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/venv \
    && grep -v '^-e ' /tmp/requirements.txt > /tmp/pins.txt \
    && pip install -r /tmp/pins.txt \
    && rm /tmp/requirements.txt /tmp/pins.txt

COPY workspace /workspace
WORKDIR /workspace/projects/gustaw/gustaw_audio_service
RUN pip install -r requirements.txt

ENTRYPOINT ["python", "-m", "gustaw_audio_service"]
CMD ["serve"]
