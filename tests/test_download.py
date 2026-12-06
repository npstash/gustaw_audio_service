"""Tests of the model download, with a fake snapshot function. No test loads a real model."""

from pathlib import Path

import pytest

from gustaw_audio_service import cli
from gustaw_audio_service.config import CONFIG_FILE, CONFIG_FOLDER, DEFAULT_CONFIG_PATH, ModelSource, load_config
from gustaw_audio_service.download import (
    DEFAULT_MODELS_DIR,
    MODELS_DIR_ENV,
    REVISION_FILE,
    DownloadError,
    download_models,
    models_dir,
)

REVISION_A = "a" * 40
REVISION_B = "b" * 40


@pytest.fixture(autouse=True)
def _empty_config_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the configuration folder of the user to a folder without config.yaml: the CLI then uses the default file."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config-home"))


class FakeSnapshot:
    """Record each call and write one file, or raise the given error."""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, str, Path, list[str] | None]] = []
        self.error = error

    def __call__(
        self, *, repo_id: str, revision: str, local_dir: Path, allow_patterns: list[str] | None
    ) -> None:
        self.calls.append((repo_id, revision, local_dir, allow_patterns))
        if self.error is not None:
            raise self.error
        (local_dir / "model.bin").write_bytes(b"model")


def _model(name: str = "m", revision: str = REVISION_A, files: tuple[str, ...] | None = None) -> ModelSource:
    return ModelSource(name=name, repo=f"org/{name}", revision=revision, files=files)


def test_download_writes_into_model_folder_and_marks_the_revision(tmp_path: Path) -> None:
    snapshot = FakeSnapshot()
    downloaded = download_models(tmp_path, [_model("m", files=("x.onnx",))], snapshot)
    assert downloaded == ["m"]
    assert snapshot.calls == [("org/m", REVISION_A, tmp_path / "m", ["x.onnx"])]
    assert (tmp_path / "m" / "model.bin").exists()
    assert (tmp_path / "m" / REVISION_FILE).read_text(encoding="utf-8").strip() == REVISION_A


def test_download_skips_a_present_model(tmp_path: Path) -> None:
    download_models(tmp_path, [_model()], FakeSnapshot())
    snapshot = FakeSnapshot()
    assert download_models(tmp_path, [_model()], snapshot) == []
    assert snapshot.calls == []


def test_download_repeats_after_a_revision_change(tmp_path: Path) -> None:
    download_models(tmp_path, [_model(revision=REVISION_A)], FakeSnapshot())
    snapshot = FakeSnapshot()
    assert download_models(tmp_path, [_model(revision=REVISION_B)], snapshot) == ["m"]
    assert len(snapshot.calls) == 1
    assert (tmp_path / "m" / REVISION_FILE).read_text(encoding="utf-8").strip() == REVISION_B


def test_failed_download_raises_and_leaves_no_marker(tmp_path: Path) -> None:
    download_models(tmp_path, [_model(revision=REVISION_A)], FakeSnapshot())
    snapshot = FakeSnapshot(OSError("network down"))
    with pytest.raises(DownloadError, match="network down"):
        download_models(tmp_path, [_model(revision=REVISION_B)], snapshot)
    assert not (tmp_path / "m" / REVISION_FILE).exists()
    # The next run tries again.
    retry = FakeSnapshot()
    assert download_models(tmp_path, [_model(revision=REVISION_B)], retry) == ["m"]


def test_first_failure_stops_the_download(tmp_path: Path) -> None:
    snapshot = FakeSnapshot(RuntimeError("bad repo"))
    with pytest.raises(DownloadError):
        download_models(tmp_path, [_model("one"), _model("two")], snapshot)
    assert [call[0] for call in snapshot.calls] == ["org/one"]


def test_models_dir_comes_from_the_environment(tmp_path: Path) -> None:
    assert models_dir({MODELS_DIR_ENV: str(tmp_path)}) == tmp_path
    assert models_dir({}) == DEFAULT_MODELS_DIR
    assert models_dir({MODELS_DIR_ENV: ""}) == DEFAULT_MODELS_DIR


def test_cli_download_gets_each_configured_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MODELS_DIR_ENV, str(tmp_path))
    snapshot = FakeSnapshot()
    assert cli.main(["download"], snapshot) == 0
    config = load_config()
    assert sorted(call[0] for call in snapshot.calls) == sorted(model.repo for model in config.models.values())
    assert sorted(call[1] for call in snapshot.calls) == sorted(model.revision for model in config.models.values())
    # A second run finds each model and downloads nothing.
    again = FakeSnapshot()
    assert cli.main(["download"], again) == 0
    assert again.calls == []


def test_cli_download_failure_exits_non_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(MODELS_DIR_ENV, str(tmp_path))
    assert cli.main(["download"], FakeSnapshot(OSError("no network"))) == cli.EXIT_FAILURE
    assert "no network" in capsys.readouterr().err


def test_cli_bad_config_exits_non_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("server: {}\n", encoding="utf-8")
    assert cli.main(["--config", str(path), "download"], FakeSnapshot()) == cli.EXIT_FAILURE
    assert "error:" in capsys.readouterr().err


def test_cli_serve_downloads_then_stops_when_a_model_does_not_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(MODELS_DIR_ENV, str(tmp_path))
    monkeypatch.setenv("GUSTAW_AUDIO_SERVICE_AUDIO_DIR", str(tmp_path / "audio"))
    snapshot = FakeSnapshot()
    # The fake download writes no model file: the voice activity detector does not load.
    assert cli.main(["--config", str(DEFAULT_CONFIG_PATH), "serve"], snapshot) == cli.EXIT_FAILURE
    assert snapshot.calls
    assert "error: the voice activity detector did not load" in capsys.readouterr().err


def test_cli_uses_the_config_file_of_the_config_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "models"
    monkeypatch.setenv(MODELS_DIR_ENV, str(models))
    user = tmp_path / "config-home" / CONFIG_FOLDER / CONFIG_FILE
    user.parent.mkdir(parents=True)
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    config = load_config()
    # The model of the first worker configuration of the file.
    model = config.models[next(iter(config.worker_configurations.values())).model]
    assert text.count(f"revision: {model.revision}") == 1
    user.write_text(text.replace(f"revision: {model.revision}", f"revision: {REVISION_A}"), encoding="utf-8")
    snapshot = FakeSnapshot()
    assert cli.main(["download"], snapshot) == 0
    assert (model.repo, REVISION_A) in [(call[0], call[1]) for call in snapshot.calls]
    assert f"configuration: {user}" in capsys.readouterr().err
    # --config replaces the file of the configuration folder.
    explicit = FakeSnapshot()
    models_explicit = tmp_path / "models-explicit"
    monkeypatch.setenv(MODELS_DIR_ENV, str(models_explicit))
    assert cli.main(["--config", str(DEFAULT_CONFIG_PATH), "download"], explicit) == 0
    assert REVISION_A not in [call[1] for call in explicit.calls]
