"""Terminal output: progress lines, sizes, and short summaries."""
from __future__ import annotations

import os
import sys
import time


def size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000


class Progress:
    """Callable progress(i, n, name): one updating line on a terminal; when output
    goes to a log, only the final "done" line. Nothing when quiet."""

    def __init__(self, label: str, quiet: bool = False, stream=None):
        self.label, self.quiet = label, quiet
        self.stream = stream or sys.stderr
        self.tty = self.stream.isatty()
        self.t0, self.last = time.time(), -1

    def __call__(self, i: int, n: int, name: str = ""):
        if self.quiet or n <= 0:
            return
        pct = 100 * i // n
        if self.tty:
            width = 24
            done = width * i // n
            bar = "█" * done + "░" * (width - done)
            line = f"\r{self.label} {bar} {i}/{n}  {name[-40:]:<40}"
            self.stream.write(line)
            self.stream.flush()
        self.last = pct

    def done(self, msg: str = ""):
        if self.quiet:
            return
        if self.tty:
            self.stream.write("\r" + " " * 100 + "\r")
        secs = time.time() - self.t0
        self.stream.write(f"{self.label}: done in {secs:.0f} s{(' — ' + msg) if msg else ''}\n")
        self.stream.flush()


def info(msg: str, quiet: bool = False):
    if not quiet:
        print(msg, file=sys.stderr)


def file_size(path: str) -> int:
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(r, f))
                   for r, _, fs in os.walk(path) for f in fs)
    return os.path.getsize(path)
