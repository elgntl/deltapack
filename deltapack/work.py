"""Work on several CPU cores at once: the parts of one tensor (each), and several tensors
(in_order). What comes out does not depend on the number of threads.

numpy, hashing and compression all work outside Python's lock, so threads are enough."""
from __future__ import annotations

import contextlib
import ctypes
import functools
import glob
import os
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait

from . import hw


class _Here(threading.local):
    item = None            # the tensor this thread works on (status.Item)
    stop = None            # set when the work it belongs to is called off
    pool = False           # a thread of the pool


here = _Here()
_pools: dict = {}          # (process, threads) -> pool: starting threads each time takes longer


class Stopped(Exception):
    """The work was called off: something else in it went wrong."""


def _pool(n: int) -> ThreadPoolExecutor:
    pool = _pools.get((os.getpid(), n))
    if pool is None:
        def begin():
            here.pool = True

        pool = _pools[os.getpid(), n] = ThreadPoolExecutor(n, "deltapack", begin)
    return pool


def at(text: str, upto: float) -> None:
    """The tensor being worked on is now at `text`; when that is done, the share `upto` of
    the work on it is done."""
    if here.item is not None:
        here.item.at(text, upto)


class _Parts:
    """Parts that several threads take one after the other."""

    def __init__(self, fn, parts):
        self.fn, self.parts, self.out = fn, parts, [None] * len(parts)
        self.item, self.stop = here.item, here.stop
        self.next = self.done = 0
        self.error = None                                   # (number of the part, exception)
        self.lock = threading.Lock()

    def run(self):
        was = here.item, here.stop
        here.item, here.stop = None, self.stop              # parts of parts don't count
        try:
            while True:
                with self.lock:
                    i = self.next
                    if self.error or i >= len(self.parts):
                        return
                    self.next += 1
                try:
                    if self.stop is not None and self.stop.is_set():
                        raise Stopped()
                    self.out[i] = self.fn(self.parts[i])
                except BaseException as e:
                    with self.lock:
                        if self.error is None or i < self.error[0]:
                            self.error = i, e
                    return
                if self.item is not None:
                    with self.lock:
                        self.done += 1
                        self.item.part(self.done, len(self.parts))
        finally:
            here.item, here.stop = was


def each(fn, parts) -> list:
    """[fn(p) for p in parts], on several cores. The thread that asks for it does its share,
    so a part may use each() too: nobody only waits."""
    todo = _Parts(fn, list(parts))
    n = min(hw.threads(), len(todo.parts))
    others = [_pool(hw.threads()).submit(todo.run) for _ in range(n - 1)] if n > 1 else []
    todo.run()
    if not all([f.cancel() for f in others]):               # those not begun aren't needed
        wait([f for f in others if not f.cancelled()])
    out, error = todo.out, todo.error
    todo.fn = todo.parts = todo.out = todo.error = None     # see _in_order
    if error:
        try:
            raise error[1]
        finally:
            del error
    return out


@functools.lru_cache(maxsize=1)
def _blas():
    """(get, set) of the number of threads of the OpenBLAS that numpy came with; None if it uses
    another library."""
    import numpy as np
    root = os.path.dirname(os.path.abspath(np.__file__))
    found = [f for d in (root + ".libs", os.path.join(root, ".libs"), os.path.join(root, ".dylibs"))
             for f in glob.glob(os.path.join(d, "*openblas*"))]
    for path in found:
        try:
            lib = ctypes.CDLL(path)                         # the one numpy has loaded
        except OSError:
            continue
        for name in ("scipy_openblas_%s_num_threads64_", "openblas_%s_num_threads64_",
                     "scipy_openblas_%s_num_threads", "openblas_%s_num_threads"):
            if hasattr(lib, name % "get") and hasattr(lib, name % "set"):
                return getattr(lib, name % "get"), getattr(lib, name % "set")
    return None


@contextlib.contextmanager
def own_threads():
    """Matrix products on the thread that asks for them. OpenBLAS's own threads keep spinning
    after each one, on the cores that ours need."""
    blas = _blas()
    before = blas[0]() if blas else 1
    if before > 1:
        blas[1](1)
    try:
        yield
    finally:
        if before > 1:
            blas[1](before)


def _wait(f: Future) -> None:
    """Until f is done; Ctrl+C gets through while waiting (on Windows it doesn't otherwise)."""
    while not f.done():
        wait([f], timeout=0.5)


def in_order(fn, items, put, cost=None, room: int | None = None) -> None:
    """put(fn(item)) for each item. Several items are worked on at a time, as long as what they
    cost (cost(item), bytes) fits into `room`; put is called by this thread, in the order of
    the items."""
    items = deque(items)
    n = hw.threads()
    if n < 2 or len(items) < 2 or here.pool:
        for x in items:
            put(fn(x))
        return
    with own_threads():
        _in_order(fn, items, put, cost, room, n)


def _in_order(fn, items, put, cost, room, n):
    """Nothing of the work is kept when this ends, also not after an error: Windows can't delete a
    file that is still open, and tensors are large. So a result or an error goes into a box that
    is emptied here: a thread of the pool still knows its last task for a moment. And an error
    knows the variables of this function, so they must not know the error: in such a circle
    everything would stay until the garbage collector comes."""
    cost = cost or (lambda x: 0)
    room = hw.room() if room is None else room
    pool, stop, going, used = _pool(n), threading.Event(), deque(), 0

    def one(x, box):
        here.stop = stop
        try:
            if stop.is_set():
                raise Stopped()
            box.append((fn(x), None))
        except BaseException as e:
            box.append((None, e))
        finally:
            here.stop = None

    try:
        while items or going:
            while items and len(going) < 2 * n and (not going or used + cost(items[0]) <= room):
                x, box = items.popleft(), []
                used += cost(x)
                going.append((pool.submit(one, x, box), box, cost(x)))
            f, box, c = going[0]
            _wait(f)
            going.popleft()
            r, error = box.pop()
            if error is not None:
                try:
                    raise error
                finally:
                    del error
            put(r)
            used -= c
            del r
    finally:
        if going:
            stop.set()
            wait([f for f, _, _ in going if not f.cancel()])
            for _, box, _ in going:
                box.clear()
        fn = None
