"""A fake of the ffmpeg command line for the tests of the decoder.

Run it as: python fake_ffmpeg.py LOG <the options of ffmpeg_arguments>. The first bytes of the
input file select the behaviour (the constants below). The fake appends one line for each event
to LOG: "start <time> <input>" and "end <time>". It writes OUTPUT_SAMPLES samples of
OUTPUT_VALUE as float32 little-endian PCM to the last argument. With the option -t, it writes at
most the samples of that time.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy

FAIL: bytes = b"FAIL"
EMPTY: bytes = b"EMPTY"
SLOW: bytes = b"SLOW"
HANG: bytes = b"HANG"

SLOW_S: float = 0.3
HANG_S: float = 30.0
OUTPUT_SAMPLES: int = 1600
OUTPUT_VALUE: float = 0.5
ERROR_TEXT: str = "fake: Invalid data found when processing input"
EXIT_CODE: int = 1
SCRIPT: Path = Path(__file__).resolve()
SAMPLE_RATE: int = 16000


def command(log: Path) -> tuple[str, ...]:
    """Return the command of the fake for the decoder."""
    return (sys.executable, str(SCRIPT), str(log))


def events(log: Path) -> list[list[str]]:
    """Return the events of the log, each as a list of its fields."""
    if not log.exists():
        return []
    return [line.split(" ") for line in log.read_text(encoding="utf-8").splitlines()]


def _log(log: Path, text: str) -> None:
    with log.open("a", encoding="utf-8") as handle:
        handle.write(text + "\n")


def main(arguments: list[str]) -> int:
    log = Path(arguments[0])
    source = Path(arguments[arguments.index("-i") + 1])
    target = Path(arguments[-1])
    data = source.read_bytes()
    _log(log, f"start {time.monotonic()} {source}")
    try:
        if data.startswith(FAIL):
            print(ERROR_TEXT, file=sys.stderr)
            return EXIT_CODE
        if data.startswith(SLOW):
            time.sleep(SLOW_S)
        if data.startswith(HANG):
            time.sleep(HANG_S)
        if data.startswith(EMPTY):
            target.write_bytes(b"")
        else:
            count = OUTPUT_SAMPLES
            if "-t" in arguments:
                count = min(count, int(float(arguments[arguments.index("-t") + 1]) * SAMPLE_RATE))
            numpy.full(count, OUTPUT_VALUE, dtype="<f4").tofile(target)
        return 0
    finally:
        _log(log, f"end {time.monotonic()}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
