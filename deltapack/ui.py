"""Terminal output: the steps of a command as they go, sizes, and short summaries."""
from __future__ import annotations

import os
import shutil
import sys
import threading
import time

from . import hw


def size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000


TICK = 0.2                # seconds between two looks at a terminal's line
LOG_EVERY = 15.0          # seconds between two lines in a log
_now = None               # the Steps being shown


def _width() -> int:
    return shutil.get_terminal_size((100, 24)).columns


def _notebook() -> bool:
    """In a notebook's own Python: no terminal, but a line can be written over."""
    shell = getattr(sys.modules.get("IPython"), "get_ipython", lambda: None)()
    return type(shell).__name__ in ("ZMQInteractiveShell", "Shell")


def clock(seconds: float) -> str:
    m, s = divmod(int(seconds + 0.5), 60)
    return f"{m // 60}:{m % 60:02d}:{s:02d}" if m >= 60 else f"{m}:{s:02d}"


def count(n: float) -> str:
    for unit in ("", " thousand", " million"):
        if n < 1000:
            return f"{n:.0f}{unit}"
        n /= 1000
    return f"{n:.1f} billion"


class Steps:
    """The steps of a command, as they go: which one, how far, how long still.

        with Steps(2) as go:
            go.step("Reading")                      # only the time
            go.step("Making the pack", 1000)        # a bar: move(done) says how far
            go.move(300, "layer 1")
            go.done("model.mbp")

    In a terminal or notebook this is one line per step that keeps moving, also while nothing is
    reported. In a log it is a line per step, and one every 15 seconds. Nothing if quiet.
    steps: how many there will be, None if that isn't known."""

    def __init__(self, steps: int | None = 1, quiet: bool = False, stream=None):
        self.steps, self.quiet = steps, quiet
        self.stream = stream or sys.stderr
        self.live = not quiet and (self.stream.isatty() or _notebook())
        enc = (getattr(self.stream, "encoding", None) or "").lower().replace("-", "")
        self.marks = "━─" if enc.startswith("utf") else "#-"
        self.t0, self.n, self.title = time.time(), 0, ""
        self.total, self.at, self.text, self.still = None, 0.0, "", False
        self.begun = self.said = self.t0
        self.shown = 0                              # letters of the line that is there now
        self.lock = threading.RLock()
        self.end = threading.Event()
        self.thread = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._stop()

    # ---------- what the work says

    def step(self, title: str, total: float | None = None, still: bool = False):
        """The next step begins. total: what move() counts up to. still: something else
        shows how it goes, such as the bars of a download."""
        global _now
        with self.lock:
            self._finish()
            self.n += 1
            if self.steps is not None:
                self.steps = max(self.steps, self.n)
            self.title, self.total, self.at, self.text = title, total or None, 0.0, ""
            self.begun = self.said = time.time()
            self.still = still
            if self.quiet:
                return
            if self.n == 1:
                self._write(hw.summary() + "\n")
            if still or not self.live:
                self._write(self._head() + "\n")
            else:
                self._draw()
            if self.thread is None:
                _now = self
                self.thread = threading.Thread(target=self._run, daemon=True, name="progress")
                self.thread.start()

    def skip(self):
        """A step that isn't needed this time."""
        with self.lock:
            self.n += 1

    def move(self, done: float, text: str = ""):
        self.at, self.text = done, text

    def __call__(self, i: int, n: int, name: str = ""):
        """The other way to say it: item i of n begins."""
        with self.lock:
            if not self.n:
                self.step("Working", n)
            self.total, self.at, self.text = n or None, i, name

    def note(self, msg: str):
        """A line above the moving one."""
        if self.quiet or self.end.is_set():
            return
        with self.lock:
            self._clear()
            self._write(msg + "\n")

    def done(self, msg: str = ""):
        """Everything is done."""
        with self.lock:
            self._finish()
            self.title = ""
        self._stop()
        if msg and not self.quiet:
            self._write(f"{msg}  ({_time(time.time() - self.t0)})\n")

    # ---------- what is shown

    def _head(self) -> str:
        return f"[{self.n}{f'/{self.steps}' if self.steps else ''}] {self.title}"

    def _write(self, text: str):
        self.stream.write(text)
        self.stream.flush()

    def _clear(self):
        if self.shown:
            self._write("\r" + " " * self.shown + "\r")
            self.shown = 0

    def _finish(self):
        """The step is over: its line stays, with the time it took."""
        if self.quiet or not self.title:
            return
        took = time.time() - self.begun
        self._clear()
        if self.live and not self.still:
            self._write(f"{self._head()}: {_time(took)}\n")
        elif took >= 1:
            self._write(f"{self._head()}: done in {_time(took)}\n")
        self.title = ""

    def _numbers(self) -> list[str]:
        """How far, for how long, how long still, how fast."""
        took = time.time() - self.begun
        if not self.total:
            return [clock(took)]
        share = min(self.at / self.total, 1.0)
        out = [f"{100 * share:.0f}%", clock(took)]
        if took >= 2 and share >= 0.02:
            out.append(f"{clock(took * (1 - share) / share)} left")
            if self.total > 1e6:
                out.append(f"{count(self.at / took)} weights/s")
        return out

    def _draw(self):
        room = max(_width() - 1, 10)
        head, numbers = self._head(), self._numbers()
        bar = 10 if self.total else 2

        def left():                                 # for the title: what moves goes first
            return room - 2 - bar - len(", ".join(numbers))
        while len(numbers) > 2 and left() < min(len(head), room // 2):
            numbers.pop()
        line = f"{_shorten(head, max(left(), 10), self.marks)}  "
        if self.total:
            width = min(24, room - len(line) - len(", ".join(numbers)) - 2)
            if width >= 8:
                full = int(width * min(self.at / self.total, 1.0))
                line += self.marks[0] * full + self.marks[1] * (width - full) + "  "
        else:
            line += "|/-\\"[int(time.time() * 5) % 4] + " "
        line += ", ".join(numbers)
        text, over = self.text, room - len(line) - 2
        if text and over >= 12:
            line += "  " + (text if len(text) <= over else "…" * (self.marks[0] != "#")
                            + text[-(over - 1):])
        line = line[:room]
        self._write("\r" + line + " " * (self.shown - len(line)))
        self.shown = len(line)

    def _run(self):
        while not self.end.wait(TICK):
            with self.lock:
                if self.end.is_set() or not self.title:
                    continue
                if self.live and not self.still:
                    self._draw()
                elif not self.live and time.time() - self.said >= LOG_EVERY:
                    self.said = time.time()
                    self._write(f"{self._head()}: {', '.join(self._numbers())}"
                                + (f" ({self.text})" if self.text else "") + "\n")

    def _stop(self):
        global _now
        with self.lock:
            self.end.set()
            self._clear()
            if _now is self:
                _now = None


def _shorten(text: str, room: int, marks: str) -> str:
    """Without its middle, if it is too long."""
    if len(text) <= room:
        return text
    dots = ".." if marks[0] == "#" else "…"
    end = (room - len(dots)) // 2
    return text[:room - len(dots) - end] + dots + text[len(text) - end:]


def _time(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 10 else f"{seconds:.0f} s" if seconds < 90 \
        else clock(seconds) + " min" * (seconds < 3600)


def info(msg: str, quiet: bool = False):
    if quiet:
        return
    if _now is not None and not _now.quiet:
        _now.note(msg)
    else:
        print(msg, file=sys.stderr)


def file_size(path: str) -> int:
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(r, f))
                   for r, _, fs in os.walk(path) for f in fs)
    return os.path.getsize(path)
