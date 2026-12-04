# Image of the audio service.
# The build context is .local_assets/build/ of the project: update.sh fills it with git archive of the commit.
# The digest pins the base image, and APT_SNAPSHOT pins the apt packages to a snapshot of the Ubuntu archive.
# The same commit thus gives the same packages on each host and at each time.
# Fixes of OS packages: set APT_SNAPSHOT to a newer time in UTC. A new base image: set its digest in BASE_IMAGE.
# Commit, then deploy. The label gustaw.base.image records BASE_IMAGE in the image.
ARG BASE_IMAGE=ubuntu:26.04@sha256:d66b366dac61b575bee2aef07e9c26e8070096fbe84a3d4d3eb0da069b5d76db
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
LABEL gustaw.base.image=${BASE_IMAGE}

ARG APT_SNAPSHOT=20261128T000000Z

# The user-space NPU driver: a pinned release of github.com/intel/linux-npu-driver for Ubuntu 26.04.
ARG NPU_DRIVER_VERSION=1.38.0
ARG NPU_DRIVER_ARCHIVE=linux-npu-driver-v1.38.0.20260910-34487311128-ubuntu2604.tar.gz
ARG NPU_DRIVER_SHA256=83685e6d92f4db1ca65e442846d487c7feb1335634b33994292ceb38f933bcc7

# compose.yaml sets the user of the process and its HOME, a tmpfs. The cache folder below HOME is a host folder:
# it holds the models, the files of the Hugging Face client and the compile caches of OpenVINO.
# The temporary audio files are in the tmpfs /tmp/audio of compose.yaml.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH=/opt/venv/bin:$PATH \
    GUSTAW_AUDIO_SERVICE_MODELS_DIR=/home/gustaw_audio_service/.cache/gustaw_audio_service/models \
    HF_HOME=/home/gustaw_audio_service/.cache/gustaw_audio_service/huggingface \
    GUSTAW_AUDIO_SERVICE_AUDIO_DIR=/tmp/audio

# Python 3.14, ffmpeg, and the GPU compute runtime (OpenCL and Level Zero) of the distribution.
# libze1 is the Level Zero loader of the distribution. libtbb12 is a dependency of the NPU compiler.
# ca-certificates from the live archive first: apt needs it for the HTTPS snapshot. Then the snapshot is an apt setting:
# with the option --snapshot on one command only, apt installs from the live archive. A failed snapshot stops the build.
# The snapshot server can fail to deliver an index file under load: apt retries each download.
RUN printf 'Acquire::Retries "10";\nAcquire::http::Timeout "120";\nAcquire::https::Timeout "120";\n' > /etc/apt/apt.conf.d/80-retries \
    && apt-get update -q \
    && apt-get install -y -q --no-install-recommends ca-certificates \
    && printf 'APT::Snapshot "%s";\n' "$APT_SNAPSHOT" > /etc/apt/apt.conf.d/90-snapshot \
    && apt-get update -q --error-on=any \
    && apt-get upgrade -y -q \
    && apt-get install -y -q --no-install-recommends python3 python3-venv curl ffmpeg \
        intel-opencl-icd libze-intel-gpu1 libze1 libtbb12 \
    && rm -rf /var/lib/apt/lists/*

# The NPU driver: the Level Zero driver and the compiler. The firmware package is for the host kernel.
RUN mkdir /tmp/npu && cd /tmp/npu \
    && curl -fsSLO "https://github.com/intel/linux-npu-driver/releases/download/v${NPU_DRIVER_VERSION}/${NPU_DRIVER_ARCHIVE}" \
    && echo "${NPU_DRIVER_SHA256}  ${NPU_DRIVER_ARCHIVE}" | sha256sum -c - \
    && tar -xzf "${NPU_DRIVER_ARCHIVE}" \
    && apt-get update -q --error-on=any \
    && apt-get install -y -q --no-install-recommends ./intel-level-zero-npu_*.deb ./intel-driver-compiler-npu_*.deb \
    && rm -rf /tmp/npu /var/lib/apt/lists/*

# The pinned packages first: Docker reuses this layer while requirements.txt does not change.
COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/venv \
    && grep -v '^-e ' /tmp/requirements.txt > /tmp/pins.txt \
    && pip install -r /tmp/pins.txt \
    && rm /tmp/requirements.txt /tmp/pins.txt

COPY . /opt/gustaw_audio_service
WORKDIR /opt/gustaw_audio_service
RUN pip install -r requirements.txt

# Declared here, not at the top: each RUN after an ARG depends on its value, and a new commit would rebuild each layer.
ARG COMMIT=unknown
ENV GUSTAW_AUDIO_SERVICE_COMMIT=${COMMIT}
ENTRYPOINT ["python", "-m", "gustaw_audio_service"]
CMD ["serve"]
