"""Keep the temporary folders of pytest in the project.

pytest makes --basetemp without its parent folder. .local_assets/ is gitignored, so a
new clone has no such folder. Make the parent folder before the first test.
"""
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

BASETEMP: Path = Path(__file__).resolve().parent / ".local_assets" / "pytest"


def pytest_configure(config: pytest.Config) -> None:
    if config.option.basetemp:
        return
    BASETEMP.parent.mkdir(parents=True, exist_ok=True)
    config.option.basetemp = str(BASETEMP)


@pytest.fixture
def fresh_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Give a new folder for the compile caches of a target test, and delete it after the test.

    NEO_CACHE_DIR is empty during the test. Thus prepare_caches sets it to a folder in this
    folder, and no test writes into the cache folder of the service.
    """
    monkeypatch.setenv("NEO_CACHE_DIR", "")
    folder = tmp_path / "caches"
    folder.mkdir()
    try:
        yield folder
    finally:
        # The blobs of the OpenVINO model cache are up to about 3 GB.
        shutil.rmtree(folder, ignore_errors=True)
