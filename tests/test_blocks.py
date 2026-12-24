"""Large streams are compressed in blocks, on every core, inside one normal xz stream."""
import lzma
import os
import shutil
import subprocess
import threading

import numpy as np
import pytest

from deltapack import hw
from deltapack import streams as Z


def one_go(b):
    return lzma.compress(b, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE,
                         filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])


def data(n, seed=0):
    d = np.random.default_rng(seed).normal(0, 1.2, n // 2 + 1)
    return np.rint(d).astype("<i2").tobytes()[:n]


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(Z, "BLOCK", 1 << 16)
    return 1 << 16


@pytest.mark.parametrize("extra", [1, 7, 1 << 16, (1 << 16) + 1, 300001])
def test_any_xz_reader_can_read_it(small, extra):
    b = data(small + extra)
    c = Z.z(b)
    assert lzma.decompress(c) == b == Z.unz(c, len(b))
    d = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)          # what every version uses
    assert d.decompress(c, len(b) + 1) == b
    assert d.eof and d.unused_data == b""                     # one stream, nothing after it
    assert len(c) < 1.1 * len(one_go(b))


def test_the_xz_tool_agrees(small, tmp_path):
    if not shutil.which("xz"):
        pytest.skip("no xz tool")
    b, p = data(5 * small + 11), tmp_path / "x.xz"
    p.write_bytes(Z.z(b))
    out = subprocess.run(["xz", "--robot", "--list", str(p)], capture_output=True, text=True,
                         check=True).stdout
    total = next(line.split("\t") for line in out.splitlines() if line.startswith("file"))
    assert total[1:3] == ["1", "6"] and int(total[4]) == len(b)      # streams, blocks, size
    assert subprocess.run(["xz", "-dc", str(p)], capture_output=True, check=True).stdout == b


@pytest.mark.parametrize("n", [0, 1, 1000, 1 << 16])
def test_small_streams_are_as_small_as_ever(small, n):
    c = Z.z(data(n))
    assert lzma.decompress(c) == data(n) and len(c) == len(one_go(data(n)))


def test_the_dictionary_is_no_larger_than_the_stream(monkeypatch):
    seen, real = [], lzma.compress

    def compress(*a, filters, **k):
        seen.append(filters[0]["dict_size"])
        return real(*a, filters=filters, **k)
    monkeypatch.setattr(Z.lzma, "compress", compress)
    for n in (1, 5000, 1 << 16, (1 << 16) + 1):
        Z.z(bytes(n))
    assert seen == [4096, 8192, 1 << 16, 1 << 17]


def test_the_bytes_do_not_depend_on_the_machine(small, monkeypatch):
    b, seen = data(9 * small + 5), []
    for cores in (1, 2, 16):
        monkeypatch.setattr(hw, "threads", lambda: cores)
        seen.append(Z.z(b))
    assert seen[0] == seen[1] == seen[2]


def test_blocks_run_at_the_same_time(small, monkeypatch):
    """Two blocks wait for each other: only possible if both are being compressed."""
    meet, real = threading.Barrier(2, timeout=20), lzma.compress

    def compress(*a, **k):
        meet.wait()
        return real(*a, **k)
    monkeypatch.setattr(hw, "threads", lambda: 2)
    monkeypatch.setattr(Z.lzma, "compress", compress)
    b = data(2 * small)
    c = Z.z(b)
    monkeypatch.undo()
    assert lzma.decompress(c) == b


def test_damage_is_still_noticed(small):
    b = data(4 * small)
    c = bytearray(Z.z(b))
    with pytest.raises(ValueError):
        Z.unz(bytes(c[:-20]), len(b))
    with pytest.raises(ValueError):
        Z.unz(bytes(c), len(b) - 1)
    c[-6] ^= 1                                                 # the footer's index size
    with pytest.raises(ValueError):
        Z.unz(bytes(c), len(b))


def test_cores_is_at_least_one():
    assert 1 <= hw.cores() <= max(1, os.cpu_count() or 1)


def test_zlib_is_not_affected(small):
    b = data(3 * small)
    assert Z.unz(Z.z(b, "zlib"), len(b)) == b and Z.z(b, "zlib")[:1] == b"\x78"
