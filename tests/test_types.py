"""Static analysis of the project: mypy in strict mode, no explicit Any."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# A use of Any: an import of it, or the name as an annotation or a type argument.
ANY_PATTERN = re.compile(r"\bimport\b.*\bAny\b|\btyping\.Any\b|[:\[,]\s*Any\b|->\s*Any\b")


def test_mypy_strict() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--config-file", str(ROOT / "mypy.ini")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_no_explicit_any() -> None:
    files = [*sorted((ROOT / "src").rglob("*.py")), *sorted((ROOT / "tests").rglob("*.py")), ROOT / "conftest.py"]
    found = [
        f"{path.relative_to(ROOT)}:{number}: {line.strip()}"
        for path in files
        if path != Path(__file__).resolve()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if ANY_PATTERN.search(line)
    ]
    assert not found, "explicit Any:\n" + "\n".join(found)
