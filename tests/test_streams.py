"""Compression settings per kind of data: the same data comes back, any reader can read it,
and it is no larger than with the settings of 0.9.1."""
import lzma
import tracemalloc
import zlib

import numpy as np
import pytest

from deltapack import st
from deltapack import streams as Z


def before(b):
    """As 0.9.1 wrote every stream."""
    return lzma.compress(b, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE,
                         filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])


def any_reader(c):
    return lzma.decompress(c) if c[:6] == b"\xfd7zXZ\0" else zlib.decompress(c)


def _mask(p, rows=1.0):
    def make(r, n):
        x = r.random(8 * n) < p
        return np.packbits(x & np.resize(np.repeat(r.random(8 * n // 1024 + 1) < rows, 1024), 8 * n))
    return make


def _diff(sd, rows=1.0):
    def make(r, n):
        x = np.rint(r.normal(0, sd, n // 2 + 1))
        return (x * np.resize(np.repeat(r.random(n // 512 + 1) < rows, 256), x.size)).astype("<i2")
    return make


DATA = {
    "a retrain's mask": ("mask", _mask(.2)),
    "half of the weights changed": ("mask", _mask(.5)),
    "few weights changed": ("mask", _mask(.02)),
    "one weight in a thousand": ("mask", _mask(.001)),
    "some rows changed": ("mask", _mask(.4, .1)),
    "the same columns in every row": ("mask", lambda r, n: np.resize(r.integers(0, 256, 896, np.uint8), n)),
    "nothing changed": ("mask", lambda r, n: np.zeros(n, np.uint8)),
    "own codes": ("codes", lambda r, n: np.clip(np.rint(r.normal(0, 3, n)), -8, 7).astype(np.int8)),
    "own codes, one row repeated": ("codes", lambda r, n: np.resize(r.integers(0, 256, 448, np.uint8), n)),
    "values": ("vals", lambda r, n: r.choice([-2, -1, 1, 2], n, p=[.02, .48, .48, .02]).astype(np.int8)),
    "differences": ("diff", _diff(4)),
    "large differences": ("diff", _diff(60)),
    "differences in a few rows": ("diff", _diff(4, .05)),
    "no differences": ("diff", lambda r, n: np.zeros(n, np.uint8)),
    "scales": ("scales", lambda r, n: (np.exp(r.normal(-6, .4, n // 2 + 1)) *
                                       r.choice([-1, 1], n // 2 + 1)).astype("<f2")),
    "places": ("places", lambda r, n: np.flatnonzero(r.random(2 * n) < .125).astype("<i4")),
    "places, all": ("places", lambda r, n: np.arange(n // 4 + 1, dtype="<i4")),
}


@pytest.mark.parametrize("name", DATA)
def test_same_data_and_no_larger(name):
    kind, make = DATA[name]
    r = np.random.default_rng(5)
    for n in (0, 1, 2, 100, 5_000, 300_000):
        b = make(r, max(n, 8)).tobytes()[:n]
        c = Z.z(b, kind=kind)
        assert any_reader(c) == b == Z.unz(c, len(b))
        assert len(c) <= 1.05 * len(before(b)) + 24, (n, len(c), len(before(b)))


@pytest.mark.parametrize("kind", Z.KINDS)
def test_blocks_are_one_normal_stream(kind, monkeypatch):
    monkeypatch.setattr(Z, "BLOCK", 1 << 14)
    b = _diff(4)(np.random.default_rng(1), 100_001).tobytes()[:100_000]
    c = Z.z(b, kind=kind)
    assert any_reader(c) == b == Z.unz(c, len(b))
    parts = Z.z_parts(lambda i, j: b[i:j], len(b), "lzma", kind)
    assert any_reader(parts) == b


def test_blocks_are_read_at_the_same_time(monkeypatch):
    import threading
    from deltapack import hw
    monkeypatch.setattr(Z, "BLOCK", 1 << 14)
    monkeypatch.setattr(hw, "threads", lambda: 2)
    b = _diff(4)(np.random.default_rng(1), 1 << 15).tobytes()[:1 << 15]
    c = Z.z(b, kind="diff")
    meet, real = threading.Barrier(2, timeout=20), Z._block
    monkeypatch.setattr(Z, "_block", lambda *a: (meet.wait(), real(*a))[1])
    assert Z.unz(c, len(b)) == b


def test_damaged_blocks_are_refused(monkeypatch):
    """Whatever byte is wrong: an error, or the data as it was (an unused bit of the header)."""
    monkeypatch.setattr(Z, "BLOCK", 1 << 12)
    b = _diff(4)(np.random.default_rng(1), 3 << 12).tobytes()[:3 << 12]
    c = Z.z(b, kind="diff")
    r, refused = np.random.default_rng(0), 0
    ends = [*range(30), *range(len(c) - 40, len(c))]
    for at in [*ends, *r.integers(0, len(c), 60)]:
        bad = bytearray(c)
        bad[at] ^= int(r.integers(1, 256))
        try:
            lzma.decompress(bytes(bad))
            normal = True
        except lzma.LZMAError:
            normal = False
        try:
            Z.unz(bytes(bad), len(b))
            ours = True
        except ValueError:
            ours, refused = False, refused + 1
        assert ours <= normal, at               # nothing that a normal reader refuses
    assert refused > 60
    for cut in (1, 11, 12, 30, len(c) // 2):
        with pytest.raises(ValueError):
            Z.unz(c[:-cut], len(b))
    with pytest.raises(ValueError):
        Z.unz(c, len(b) - 1)


def test_a_stream_in_parts(monkeypatch):
    monkeypatch.setattr(Z, "BLOCK", 1 << 14)
    for kind in Z.KINDS:
        b = _mask(.2)(np.random.default_rng(1), 100_001).tobytes()
        s = Z.Stream(Z.z(b, kind=kind))
        assert b"".join(s.read(9_999) for _ in range(11)) == b
        s.end()


@pytest.mark.parametrize("kind", ["mask", "codes", "vals", "diff", "places"])
def test_compressing_takes_little_memory(kind):
    """The table of a large model is a stream of a gigabyte."""
    rng = np.random.default_rng(0)
    data = {"mask": lambda n: np.packbits(rng.random(8 * n) < 0.4),
            "codes": lambda n: rng.integers(0, 256, n, np.uint8),
            "vals": lambda n: np.where(rng.random(n) < 0.8, 1, -1).astype(np.int8),
            "diff": lambda n: rng.integers(-40, 40, n // 2).astype("<i2"),
            "places": lambda n: np.cumsum(rng.integers(1, 9, n // 4)).astype("<i4")}[kind](1 << 23)
    tracemalloc.start()
    try:
        c = Z.z(st.bytes_of(data), "lzma", kind)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert Z.unz(c, 1 << 23) == data.tobytes()
    assert peak < 3 * (1 << 23) + 4 * 11e6 * (kind not in ("mask", "codes"))   # xz: 11 MB a core
