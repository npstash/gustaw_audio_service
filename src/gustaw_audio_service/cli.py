"""The command line of the service.

  python -m gustaw_audio_service [--config FILE] download   download the models into the models folder
  python -m gustaw_audio_service [--config FILE] serve      download the models, then start the service

Without --config, the service uses config.yaml of its configuration folder, if it exists, else
config/config.yaml of the project.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from gustaw_audio_service.config import Config, ConfigError, load_config, select_config_path
from gustaw_audio_service.download import (
    DownloadError,
    SnapshotFunction,
    download_models,
    hugging_face_snapshot,
    models_dir,
)
from gustaw_audio_service.main.server import default_components, run
from gustaw_audio_service.worker.registry import UnknownEngineError

EXIT_OK: int = 0
EXIT_FAILURE: int = 1


def _download(config_path: Path, snapshot: SnapshotFunction) -> Config | None:
    """Load the configuration and download its models. Return None after an error."""
    try:
        print(f"configuration: {config_path}", file=sys.stderr)
        config = load_config(config_path)
        root = models_dir()
        print(f"models folder: {root}", file=sys.stderr)
        downloaded = download_models(root, config.models.values(), snapshot)
    except (ConfigError, DownloadError) as error:
        print(f"error: {error}", file=sys.stderr)
        return None
    for name in config.models:
        state = "downloaded" if name in downloaded else "present"
        print(f"{name}: {state}", file=sys.stderr)
    return config


def _serve(config: Config) -> int:
    try:
        components = default_components(config, models_dir())
    except UnknownEngineError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILURE
    return run(config, components)


def main(argv: Sequence[str] | None = None, snapshot: SnapshotFunction = hugging_face_snapshot) -> int:
    """Run one sub-command. Return the exit code."""
    parser = argparse.ArgumentParser(prog="gustaw_audio_service", description="The audio service.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="the configuration file; default: config.yaml of the configuration folder, else config/config.yaml",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="download the models into the models folder")
    commands.add_parser("serve", help="download the models, then start the service")
    args = parser.parse_args(argv)
    command: str = args.command
    explicit: Path | None = args.config
    config_path = select_config_path(explicit)

    config = _download(config_path, snapshot)
    if config is None:
        return EXIT_FAILURE
    if command == "download":
        return EXIT_OK
    return _serve(config)
