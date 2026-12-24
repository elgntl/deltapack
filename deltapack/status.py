"""How far a step is: the weights that are done, with the part of the tensors that are being
worked on. pack_base, pack_delta and the others report here; ui.Steps shows it."""
from __future__ import annotations

import contextlib
import threading

from .work import here


class Item:
    """One tensor. Its work has stages: at("compressing", 0.9) says that the stage that ends
    with 90% of the work begins; the parts of work.each() move it on within the stage."""

    def __init__(self, track: "Track", name: str, size: float):
        self.track, self.name, self.size = track, name, size
        self.text, self.low, self.high, self.share = "", 0.0, 0.0, 0.0

    def at(self, text: str, upto: float):
        self.low = max(self.high, self.share)
        self.high = max(self.low, min(upto, 1.0))
        self.text = text
        self.track._move(self, self.low)

    def part(self, k: int, n: int):
        self.track._move(self, self.low + (self.high - self.low) * k / n)


class Track:
    """The tensors of one step. progress: None, something with step(title, total) and
    move(done, text) such as ui.Steps, or a function (i, n, name) that is called before each
    tensor. sizes: the work each tensor is, usually its number of weights."""

    def __init__(self, progress, title: str, sizes: dict):
        self.sizes, self.done, self.begun = sizes, 0.0, 0
        self.move = getattr(progress, "move", None)
        self.call = progress if progress is not None and self.move is None else None
        self.lock = threading.Lock()
        if self.move:
            progress.step(title, sum(sizes.values()))

    @contextlib.contextmanager
    def on(self, name: str):
        """While this thread works on the tensor `name`."""
        with self.lock:
            i, self.begun = self.begun, self.begun + 1
            if self.call:
                self.call(i, len(self.sizes), name)
        if not self.move:
            yield
            return
        item, before = Item(self, name, self.sizes[name]), here.item
        here.item = item
        try:
            yield
            self._move(item, 1.0)
        finally:
            here.item = before

    def _move(self, item: Item, share: float):
        with self.lock:
            if share > item.share:
                self.done += (share - item.share) * item.size
                item.share = share
            self.move(self.done, f"{item.name}: {item.text}" if item.text else item.name)


def step(progress, title: str, total: float | None = None):
    """A step that isn't a loop over tensors; returns move(done, text)."""
    if hasattr(progress, "step"):
        progress.step(title, total)
        return progress.move
    return lambda done, text="": None


class Within:
    """The steps of a part of something larger, each with the part's name before it."""

    def __init__(self, progress, name: str):
        self.progress, self.name = progress, name
        self.move, self.note = progress.move, getattr(progress, "note", None)

    def step(self, title: str, total: float | None = None):
        self.progress.step(f"{self.name}: {title[:1].lower()}{title[1:]}", total)
