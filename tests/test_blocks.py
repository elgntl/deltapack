"""Large streams are compressed in blocks, on every core, inside one normal xz stream."""
import lzma
import os
import shutil
import subprocess
import threading

import numpy as np
import pytest

from deltapack import quant as Q


def one_go(b):
    return lzma.compress(b, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE,
                         filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])


def data(n, seed=0):
    d = np.random.default_rng(seed).normal(0, 1.2, n // 2 + 1)
    return np.rint(d).astype("<i2").tobytes()[:n]


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(Q, "XZ_BLOCK", 1 << 16)
    return 1 << 16


@pytest.mark.parametrize("extra", [1, 7, 1 << 16, (1 << 16) + 1, 300001])
def test_any_xz_reader_can_read_it(small, extra):
    b = data(small + extra)
    c = Q.z(b)
    assert lzma.decompress(c) == b == Q.unz(c, len(b))
    d = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)          # what every version uses
    assert d.decompress(c, len(b) + 1) == b
    assert d.eof and d.unused_data == b""                     # one stream, nothing after it
    assert len(c) < 1.1 * len(one_go(b))


def test_the_xz_tool_agrees(small, tmp_path):
    if not shutil.which("xz"):
        pytest.skip("no xz tool")
    b, p = data(5 * small + 11), tmp_path / "x.xz"
    p.write_bytes(Q.z(b))
    out = subprocess.run(["xz", "--robot", "--list", str(p)], capture_output=True, text=True,
                         check=True).stdout
    total = next(line.split("\t") for line in out.splitlines() if line.startswith("file"))
    assert total[1:3] == ["1", "6"] and int(total[4]) == len(b)      # streams, blocks, size
    assert subprocess.run(["xz", "-dc", str(p)], capture_output=True, check=True).stdout == b


@pytest.mark.parametrize("n", [0, 1, 1000, 1 << 16])
def test_small_streams_stay_byte_for_byte_the_same(small, n):
    assert Q.z(data(n)) == one_go(data(n))


KINDS = {
    "changes": lambda r, n: r.choice([-2, -1, 1, 2], n, p=[.02, .48, .48, .02]).astype(np.int8),
    "mask": lambda r, n: np.packbits(r.random(8 * n) < .07),
    "scales": lambda r, n: np.exp(r.normal(-6, .4, n // 2 + 1)).astype("<f2"),
    "places": lambda r, n: np.sort(r.integers(0, 40 * n, n // 4 + 1)).astype("<i4"),
    "random": lambda r, n: r.integers(0, 256, n, np.uint8),
    "zeros": lambda r, n: np.zeros(n, np.uint8),
    "words": lambda r, n: np.frombuffer(b" ".join(r.choice(
        [b"the", b"model", b"delta", b"pack", b"weights"], n // 4 + 1)), np.uint8),
}


@pytest.mark.parametrize("kind", KINDS)
def test_a_small_dictionary_gives_the_same_bytes(kind):
    """The compressor's tables fit the stream; the stream is the one 0.9.0 wrote."""
    rng = np.random.default_rng(3)
    for n in (1, 2, 5, 100, 4095, 4096, 4097, 70_000, 300_001):
        b = KINDS[kind](rng, n).tobytes()[:n]
        assert Q.z(b) == one_go(b), n


def test_the_dictionary_is_no_larger_than_the_stream(monkeypatch):
    seen, real = [], lzma.compress

    def compress(*a, filters, **k):
        seen.append(filters[0]["dict_size"])
        return real(*a, filters=filters, **k)
    monkeypatch.setattr(Q.lzma, "compress", compress)
    for n in (1, 5000, 1 << 16, (1 << 16) + 1):
        Q.z(bytes(n))
    assert seen == [4096, 8192, 1 << 16, 1 << 17]


def test_the_bytes_do_not_depend_on_the_machine(small, monkeypatch):
    b, seen = data(9 * small + 5), []
    for cores in (1, 2, 16):
        monkeypatch.setattr(Q, "cores", lambda: cores)
        seen.append(Q.z(b))
    assert seen[0] == seen[1] == seen[2]


def test_blocks_run_at_the_same_time(small, monkeypatch):
    """Two blocks wait for each other: only possible if both are being compressed."""
    meet, real = threading.Barrier(2, timeout=20), lzma.compress

    def compress(*a, **k):
        meet.wait()
        return real(*a, **k)
    monkeypatch.setattr(Q, "cores", lambda: 2)
    monkeypatch.setattr(Q.lzma, "compress", compress)
    b = data(2 * small)
    c = Q.z(b)
    monkeypatch.undo()
    assert lzma.decompress(c) == b


def test_damage_is_still_noticed(small):
    b = data(4 * small)
    c = bytearray(Q.z(b))
    with pytest.raises(ValueError):
        Q.unz(bytes(c[:-20]), len(b))
    with pytest.raises(ValueError):
        Q.unz(bytes(c), len(b) - 1)
    c[-6] ^= 1                                                 # the footer's index size
    with pytest.raises(ValueError):
        Q.unz(bytes(c), len(b))


def test_cores_is_at_least_one():
    assert 1 <= Q.cores() <= max(1, os.cpu_count() or 1)


def test_zlib_is_not_affected(small):
    b = data(3 * small)
    assert Q.unz(Q.z(b, "zlib"), len(b)) == b and Q.z(b, "zlib")[:1] == b"\x78"
