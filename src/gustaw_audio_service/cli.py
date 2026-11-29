"""The command line of the service.

  python -m gustaw_audio_service download   download the models into the models folder
  python -m gustaw_audio_service serve      download the models, then start the service
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from gustaw_audio_service.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from gustaw_audio_service.download import (
    DownloadError,
    SnapshotFunction,
    download_models,
    hugging_face_snapshot,
    models_dir,
)

EXIT_OK: int = 0
EXIT_FAILURE: int = 1


def _download(config_path: Path, snapshot: SnapshotFunction) -> int:
    try:
        config = load_config(config_path)
        root = models_dir()
        print(f"models folder: {root}", file=sys.stderr)
        downloaded = download_models(root, config.models.values(), snapshot)
    except (ConfigError, DownloadError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILURE
    for name in config.models:
        state = "downloaded" if name in downloaded else "present"
        print(f"{name}: {state}", file=sys.stderr)
    return EXIT_OK


def main(argv: Sequence[str] | None = None, snapshot: SnapshotFunction = hugging_face_snapshot) -> int:
    """Run one sub-command. Return the exit code."""
    parser = argparse.ArgumentParser(prog="gustaw_audio_service", description="The audio service.")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="the configuration file"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="download the models into the models folder")
    commands.add_parser("serve", help="download the models, then start the service")
    args = parser.parse_args(argv)
    command: str = args.command
    config_path: Path = args.config

    result = _download(config_path, snapshot)
    if result != EXIT_OK or command == "download":
        return result
    print("error: serve is not implemented", file=sys.stderr)
    return EXIT_FAILURE
