#!/usr/bin/env bash
# Commands of the audio service on the host. update.sh builds and runs the container.
#   run.sh test [pytest args]         in a venv: install the dev requirements and run the tests (CI)
#   run.sh download [--config FILE]   in a venv: download the models into the models folder
# The models folder is GUSTAW_AUDIO_SERVICE_MODELS_DIR, else .local_assets/models/ of the project.
set -euo pipefail
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$dir"

venv() {
    local py=python3.14
    command -v "$py" >/dev/null 2>&1 || py=python3
    [[ -x .venv/bin/python ]] || "$py" -m venv .venv
    # The bytecode caches of each Python of the runtime go into .local_assets/.
    .venv/bin/python -c 'import pathlib, sys, sysconfig; pathlib.Path(sysconfig.get_paths()["purelib"], "local-assets-pycache.pth").write_text(f"import sys; sys.pycache_prefix = {sys.argv[1]!r}\n")' "$dir/.local_assets/pycache"
    if ! cmp -s requirements.txt .venv/requirements.txt 2>/dev/null; then
        .venv/bin/python -m pip install --quiet --upgrade pip
        .venv/bin/python -m pip install --quiet -r requirements.txt
        cp requirements.txt .venv/requirements.txt
    fi
}

case "${1:-}" in
    test)
        shift
        venv
        .venv/bin/python -m pip install --quiet -r requirements-dev.txt
        exec .venv/bin/python -m pytest tests "$@" ;;
    download)
        shift
        venv
        # The Hugging Face client keeps its own files in the project.
        export HF_HOME="${HF_HOME:-$dir/.local_assets/huggingface}"
        # The options go before the sub-command: they are options of the main parser.
        exec .venv/bin/python -m gustaw_audio_service "$@" download ;;
    *)
        echo "usage: run.sh test [pytest args] | run.sh download [--config FILE]; update.sh builds and runs the container" >&2
        exit 2 ;;
esac
