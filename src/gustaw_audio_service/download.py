"""Download the models of the configuration from Hugging Face into the models folder.

Each model goes into the folder <models folder>/<model name>/. After a complete download, the
file REVISION_FILE in that folder holds the revision. A model with the same revision in that
file is present, and the download skips it.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Protocol

from gustaw_audio_service.config import PROJECT_DIR, ModelSource

# The environment variable that sets the models folder. The image sets it to models/ of the cache folder.
MODELS_DIR_ENV: str = "GUSTAW_AUDIO_SERVICE_MODELS_DIR"
DEFAULT_MODELS_DIR: Path = PROJECT_DIR / ".local_assets" / "models"
REVISION_FILE: str = ".revision"


class DownloadError(Exception):
    """A model download failed."""


class SnapshotFunction(Protocol):
    """Download the files of one repository at one revision into a folder."""

    def __call__(
        self, *, repo_id: str, revision: str, local_dir: Path, allow_patterns: list[str] | None
    ) -> None: ...


def hugging_face_snapshot(
    *, repo_id: str, revision: str, local_dir: Path, allow_patterns: list[str] | None
) -> None:
    """Download with huggingface_hub.snapshot_download."""
    # Import here: the import of huggingface_hub is slow, and the tests do not need it.
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=local_dir,
        allow_patterns=allow_patterns,
    )


def models_dir(environ: Mapping[str, str] = os.environ) -> Path:
    """Return the models folder: the value of MODELS_DIR_ENV, else DEFAULT_MODELS_DIR."""
    value = environ.get(MODELS_DIR_ENV, "")
    return Path(value) if value else DEFAULT_MODELS_DIR


def model_dir(root: Path, model: ModelSource) -> Path:
    """Return the folder of one model."""
    return root / model.name


def is_present(root: Path, model: ModelSource) -> bool:
    """Return True if the folder of the model holds a complete download of its revision."""
    marker = model_dir(root, model) / REVISION_FILE
    try:
        return marker.read_text(encoding="utf-8").strip() == model.revision
    except OSError:
        return False


def download_model(root: Path, model: ModelSource, snapshot: SnapshotFunction) -> bool:
    """Download one model if it is not present. Return True if a download occurred."""
    if is_present(root, model):
        return False
    target = model_dir(root, model)
    marker = target / REVISION_FILE
    try:
        # Remove the marker of another revision. It stays absent until the new download is complete.
        marker.unlink(missing_ok=True)
        target.mkdir(parents=True, exist_ok=True)
        snapshot(
            repo_id=model.repo,
            revision=model.revision,
            local_dir=target,
            allow_patterns=list(model.files) if model.files is not None else None,
        )
        marker.write_text(model.revision + "\n", encoding="utf-8")
    except Exception as error:
        raise DownloadError(
            f"download of {model.name} ({model.repo}@{model.revision}) failed: {error}"
        ) from error
    return True


def download_models(
    root: Path, models: Iterable[ModelSource], snapshot: SnapshotFunction = hugging_face_snapshot
) -> list[str]:
    """Download each model that is not present. Return the names of the downloaded models.

    The first failure stops the download and raises DownloadError.
    """
    downloaded: list[str] = []
    for model in models:
        if download_model(root, model, snapshot):
            downloaded.append(model.name)
    return downloaded
