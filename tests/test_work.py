"""Several cores: the same result in the same order, errors get through, nothing gets stuck."""
import gc
import os
import threading
import time
import weakref

import numpy as np
import pytest

from deltapack import hw, pack as P, work


@pytest.fixture(params=[1, 2, 8])
def threads(request, monkeypatch):
    monkeypatch.setattr(hw, "threads", lambda: request.param)
    return request.param


def test_results_come_in_order(threads):
    got = []
    me = threading.get_ident()

    def put(x):
        assert threading.get_ident() == me                    # one writer
        got.append(x)

    def fn(x):
        time.sleep(0.004 * (x % 3))
        return sum(work.each(lambda y: x * y, range(5)))      # parts of an item
    work.in_order(fn, range(40), put)
    assert got == [10 * x for x in range(40)]


def test_parts_of_parts_of_parts(threads):
    def deep(x, n):
        return x if n == 0 else sum(work.each(lambda y: deep(y, n - 1), [x] * 4))
    done = []
    work.in_order(lambda x: deep(x, 3), range(20), done.append)
    assert done == [64 * x for x in range(20)]


def test_an_error_calls_off_the_rest(threads):
    begun, got = [], []

    def fn(x):
        begun.append(x)
        if x == 3:
            raise KeyError("three")
        return work.each(lambda y: time.sleep(0.005), range(4)) and x
    with pytest.raises(KeyError, match="three"):
        work.in_order(fn, range(500), got.append)
    assert got == [0, 1, 2] and len(begun) < 60
    n = len(begun)
    time.sleep(0.05)
    assert len(begun) == n and work.here.stop is None


def test_an_error_of_the_writer_calls_off_the_rest(threads):
    begun = []

    def put(x):
        raise OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        work.in_order(lambda x: begun.append(x), range(500), put)
    assert len(begun) < 60


def test_memory_is_shared_out(monkeypatch):
    """Together never more than the room, except for one item that is too large anyway."""
    monkeypatch.setattr(hw, "threads", lambda: 8)
    lock, now, most, alone = threading.Lock(), [0], [0], []
    sizes = [5, 60, 200, 30, 30, 30, 30, 30, 100, 1, 1, 1] * 3

    def fn(x):
        with lock:
            now[0] += x
            most[0] = max(most[0], now[0] if x != 200 else 0)
            alone.append(x != 200 or now[0] == 200)
        time.sleep(0.003)
        return x

    def put(x):
        with lock:
            now[0] -= x
    work.in_order(fn, sizes, put, cost=lambda x: x, room=100)
    assert 60 < most[0] <= 100 and all(alone)


def test_numpy_does_not_start_threads_of_its_own_meanwhile(monkeypatch):
    blas = work._blas()
    if blas is None or blas[0]() < 2:
        pytest.skip("numpy's matrix products use one thread anyway")
    monkeypatch.setattr(hw, "threads", lambda: 2)
    seen, before = [], blas[0]()
    work.in_order(lambda x: seen.append(blas[0]()), range(4), lambda r: None)
    assert seen == [1] * 4 and blas[0]() == before


def test_threads_can_be_set(monkeypatch):
    monkeypatch.setattr(hw, "_threads", None)
    monkeypatch.setenv("DELTAPACK_THREADS", "3")
    assert hw.threads() == 3
    hw.set_threads(5)
    assert hw.threads() == 5
    hw.set_threads(None)
    for bad in ("0", "-1", "many"):
        monkeypatch.setenv("DELTAPACK_THREADS", bad)
        with pytest.raises(ValueError, match="DELTAPACK_THREADS"):
            hw.threads()
        with pytest.raises(ValueError, match="--threads"):
            hw.set_threads(bad)


def test_little_memory_means_fewer_threads(monkeypatch):
    monkeypatch.setattr(hw, "cores", lambda: 32)
    monkeypatch.delenv("DELTAPACK_THREADS", raising=False)
    for free, want in ((0, 32), (100 << 30, 32), (1 << 30, 10), (1 << 20, 1)):
        monkeypatch.setattr(hw, "memory", lambda: (1 << 40, free))
        hw._by_memory.cache_clear()
        assert hw.threads() == want
    hw._by_memory.cache_clear()


def test_what_this_computer_has():
    total, free = hw.memory()
    assert 0 <= free <= total and (total == 0 or total > 1 << 28)
    assert hw.cores() >= 1 and hw.room() > 0
    line = hw.summary()
    assert line.startswith("deltapack ") and "core" in line and "\n" not in line


def test_a_limit_of_the_container_counts(monkeypatch):
    files = {"/sys/fs/cgroup/cpu.max": "150000 100000", "/sys/fs/cgroup/memory.max": str(2 << 30),
             "/sys/fs/cgroup/memory.current": str(1 << 30),
             "/sys/fs/cgroup/memory.stat": f"anon 5\ninactive_file {1 << 29}",
             "/proc/meminfo": "MemTotal: 67108864 kB\nMemFree: 1 kB\nMemAvailable: 33554432 kB"}
    monkeypatch.setattr(hw, "_read", lambda p: files.get(p, ""))
    monkeypatch.setattr(hw.sys, "platform", "linux")
    monkeypatch.setattr(hw.os, "sched_getaffinity", lambda _: set(range(16)), raising=False)
    hw._quota.cache_clear()
    try:
        assert hw.cores() == 2
        assert hw.memory() == (2 << 30, (1 << 30) + (1 << 29))
        files["/sys/fs/cgroup/cpu.max"] = "max 100000"
        hw._quota.cache_clear()
        assert hw.cores() == 16
    finally:
        hw._quota.cache_clear()


def test_arrays_made_by_threads_are_right(threads):
    a = np.random.default_rng(0).random((300, 1000))
    out = np.empty(300)
    work.each(lambda i: out.__setitem__(i, a[i].sum()), range(300))
    assert np.array_equal(out, a.sum(axis=1))


class Big:
    """Stands for a tensor or an open file."""


@pytest.mark.parametrize("how", ["each", "in_order", "both"])
def test_an_error_lets_go_of_what_was_worked_on(how, monkeypatch):
    """Not only when the garbage collector comes by: Windows can't delete a pack that is still
    open, and tensors are large."""
    monkeypatch.setattr(hw, "threads", lambda: 4)
    seen = []

    def part(x):
        big = Big()
        seen.append(weakref.ref(big))
        if x == 5:
            raise ValueError("no")
        return big

    def item(x):
        return work.each(part, range(8)) if how == "both" else part(x)

    gc.collect()
    gc.disable()
    try:
        for _ in range(200):
            seen.clear()
            with pytest.raises(ValueError):
                if how == "each":
                    work.each(part, range(8))
                else:
                    work.in_order(item, range(8), lambda r: None)
            assert seen and not any(r() for r in seen)
    finally:
        gc.enable()


@pytest.mark.parametrize("how", ["each", "in_order"])
def test_nothing_is_kept_after_the_work(how, monkeypatch):
    monkeypatch.setattr(hw, "threads", lambda: 4)
    gc.disable()
    try:
        for _ in range(200):
            big = Big()
            seen = weakref.ref(big)
            if how == "each":
                work.each(lambda x, big=big: big, range(8))
            else:
                work.in_order(lambda x, big=big: big, range(8), lambda r: None)
            del big
            assert seen() is None
    finally:
        gc.enable()


@pytest.mark.skipif(not os.path.exists("/proc/self/maps"), reason="needs Linux")
def test_a_refused_pack_is_closed(tmp_path, pair, monkeypatch):
    monkeypatch.setattr(hw, "threads", lambda: 4)
    good, bad = str(tmp_path / "good.mbp"), str(tmp_path / "bad.mbp")
    P.pack_base(pair[0], good)
    data = bytearray(open(good, "rb").read())
    data[-200:] = bytes(200)
    with open(bad, "wb") as f:
        f.write(data)
    gc.collect()
    gc.disable()
    try:
        with pytest.raises(P.IntegrityError):
            P.Pack(bad).verify()
        assert bad not in open("/proc/self/maps").read()
        P.Pack(good).verify()
        assert good not in open("/proc/self/maps").read()
    finally:
        gc.enable()
