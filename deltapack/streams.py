"""Compression of a delta's streams (SPEC §3.3). Every reader of xz and zlib can read them;
only the settings are chosen here, by the kind of data, and they don't change the data."""
from __future__ import annotations

import lzma
import zlib

import numpy as np

from .work import each

CODECS = ("zlib", "lzma", "v4")
_XZ_MAGIC = b"\xfd7zXZ\x00"
_DP4R_MAGIC = b"DP4R"
_DP4S_MAGIC = b"DP4S"
_XZ_START = bytes.fromhex("fd377a585a000000ff12d941")        # xz without check sums
_NOTHING = _XZ_START + bytes.fromhex("000000001cdf4421"     # b"" as xz
                                     "06729e7a010000000000595a")
BLOCK = 1 << 21           # longer streams are compressed in blocks of this size (encoder only)
_FAST, _BEST = lzma.MODE_FAST, lzma.MODE_NORMAL
_K, _M = 1 << 10, 1 << 20

# Measured on real deltas (docs/speed-0.10.md). Changed codes are mostly noise: a long search
# for repeats finds nothing, and settings that suit the numbers' layout matter more. That
# depends on the delta, so where a kind has two settings, the quick one is used if a sample is
# about as small with it.
_THOROUGH = dict(preset=9 | lzma.PRESET_EXTREME, dict_size=_M)
KINDS = {
    # nonzero changes of 4-bit codes, int8: mostly ±1
    "vals": [dict(mode=_BEST, mf=lzma.MF_BT4, nice_len=48, depth=24, lc=4, lp=0, pb=0, dict_size=_M)],
    # changes of 8-bit codes, int16
    "diff": [dict(mode=_BEST, mf=lzma.MF_BT2, nice_len=8, depth=4, lc=3, lp=1, pb=1,
                  dict_size=64 * _K),
             dict(mode=_BEST, mf=lzma.MF_BT4, nice_len=64, depth=32, lc=3, lp=1, pb=1, dict_size=_M)],
    # fp16
    "scales": [dict(mode=_BEST, mf=lzma.MF_BT3, nice_len=32, depth=32, lc=0, lp=1, pb=1,
                    dict_size=_M)],
    # growing int32
    "places": [dict(mode=_FAST, mf=lzma.MF_HC4, nice_len=16, depth=4, lc=0, lp=2, pb=2,
                    dict_size=64 * _K), _THOROUGH],
    # bits that say which codes changed, and codes themselves: see _huffman
    "mask": [dict(mode=_BEST, mf=lzma.MF_BT4, nice_len=64, depth=32, lc=4, lp=0, pb=0,
                  dict_size=_M), _THOROUGH],
}
KINDS["codes"] = KINDS["mask"]
_ANY = dict(preset=9 | lzma.PRESET_EXTREME, dict_size=8 * _M)
_SAMPLE = 1 << 16
_SAMPLES = {"diff": 1 << 19}     # the quick settings need a while to get as small


def _xz(b, how: dict = _ANY) -> bytes:
    """One xz stream of one block. The dictionary just holds the data: for a larger one, a
    table of its size would have to be cleared first."""
    fits = max(4096, 1 << (len(b) - 1).bit_length())
    how = dict(how, id=lzma.FILTER_LZMA2, dict_size=min(how["dict_size"], fits))
    return lzma.compress(b, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE, filters=[how])


def _settings(kind: str | None, get, total: int) -> dict:
    """How to compress this data: the first (quickest) settings of its kind that make a sample
    from its middle about as small as the others do."""
    if kind is None:
        return _ANY
    if len(KINDS[kind]) == 1:
        return KINDS[kind][0]
    size = _SAMPLES.get(kind, _SAMPLE)
    at = max(0, total - size) // 2 // 4 * 4
    some = get(at, min(at + size, total))
    sizes = each(lambda how: len(_xz(some, how)), KINDS[kind])
    least = min(sizes) if total <= size else 1.01 * min(sizes)
    return next(how for how, n in zip(KINDS[kind], sizes) if n <= least)


def _commonest(b) -> float:
    """Share of the most common byte."""
    a = np.frombuffer(b, np.uint8)
    # A part at a time: bincount makes 8 bytes of each.
    step = 1 << 18
    parts = each(lambda i: np.bincount(a[i:i + step], minlength=256), range(0, a.size, step))
    return float(sum(parts).max()) / a.size if parts else 0.0


def _deflate(b, level: int, strategy: int) -> bytes:
    c, v = zlib.compressobj(level, zlib.DEFLATED, 15, 9, strategy), memoryview(b)
    return b"".join([*(c.compress(v[i:i + _M]) for i in range(0, len(v), _M)), c.flush()])


def _huffman(b) -> bytes | None:
    """b with short codes for common bytes (zlib without its search for repeats), if that is
    about as small as lzma: when there are no repeats to find. It is written about 30 times as
    fast and read 5 times as fast."""
    n = len(b)
    if n < 256 or _commonest(b) > 0.75:
        return None
    v = memoryview(b)
    part = _SAMPLE // 4
    some = b"".join(v[i:i + part] for i in range(0, n, max(part, n // 4))[:4])
    ways = {s: len(_deflate(some, 9, s)) for s in (zlib.Z_HUFFMAN_ONLY, zlib.Z_RLE)}
    if len(_deflate(some, 6, zlib.Z_DEFAULT_STRATEGY)) < 0.97 * ways[zlib.Z_HUFFMAN_ONLY]:
        return None                                          # repeats: lzma finds more of them
    return _deflate(b, 9, min(ways, key=ways.get))


# --------------------------------------------------------------- blocks

def _varint(n: int) -> bytes:
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    return bytes(out) + bytes([n])


def _number(b, at: int) -> tuple[int, int]:
    """(value, place after it) of a _varint."""
    n = shift = 0
    while True:
        n |= (b[at] & 127) << shift
        shift, at = shift + 7, at + 1
        if b[at - 1] < 128:
            return n, at
        if shift > 56:
            raise ValueError("number too long")


def _crc(b) -> bytes:
    return zlib.crc32(b).to_bytes(4, "little")


def _xz_blocks(get, total: int, kind: str | None = None) -> bytes:
    """One xz stream of independently compressed blocks, which any xz reader accepts. The
    bytes depend only on the data, not on the number of cores. get(start, stop): that part
    of the data, asked for when its block's turn has come."""
    how = _settings(kind, get, total)

    def one(i):
        part = get(i, min(i + BLOCK, total))
        c = _xz(part, how)
        # header (12 bytes), one block, index, footer (12: CRC32, index size, flags, "YZ")
        block_end = len(c) - 12 - 4 * (int.from_bytes(c[-8:-4], "little") + 1)
        # The index has the block's size without its padding, then the data's size.
        size, _ = _number(c, block_end + 2)
        return c[:12], c[12:block_end], _varint(size) + _varint(len(part)), c[-4:-2]

    parts = each(one, range(0, total, BLOCK))
    index = b"\0" + _varint(len(parts)) + b"".join(p[2] for p in parts)
    index += bytes(-len(index) % 4)
    tail = (len(index) // 4).to_bytes(4, "little") + parts[0][3]
    return b"".join([parts[0][0], *(p[1] for p in parts), index, _crc(index),
                     _crc(tail), tail, b"YZ"])


def blocks(b) -> list[tuple] | None:
    """The blocks of a stream: [(start, end, dictionary, offset in the data, size)]. None if it
    has one block or isn't laid out as _xz_blocks does it; then it is for the normal reader."""
    b = memoryview(b)
    if len(b) < 36 or len(b) % 4 or b[:12] != _XZ_START or b[-4:] != b"\0\0YZ" \
            or b[-12:-8] != _crc(b[-8:-2]):
        return None
    size = 4 * (int.from_bytes(b[-8:-4], "little") + 1)
    first = len(b) - 12 - size                               # where the index begins
    index = b[first:-12]
    if first < 12 or index[0] != 0 or index[-4:] != _crc(index[:-4]):
        return None
    out, at, offset = [], 12, 0
    try:
        n, i = _number(index, 1)
        if n < 2 or n > len(b) // 12:
            return None
        for _ in range(n):
            packed, i = _number(index, i)
            size, i = _number(index, i)
            head = b[at:at + 12]
            end = at + packed
            after = end + -packed % 4
            if (after > first or packed <= 12 or head[:4] != b"\x02\x00\x21\x01" or head[4] > 40
                    or head[5:8] != b"\0\0\0" or head[8:] != _crc(head[:8]) or any(b[end:after])):
                return None
            out.append((at + 12, end, (2 | head[4] & 1) << (head[4] // 2 + 11), offset, size))
            at, offset = after, offset + size
    except (IndexError, ValueError):
        return None
    return out if at == first and not any(index[i:-4]) and len(index) - 4 - i < 4 else None


def _block(b, where: tuple) -> bytes:
    """The data of one block."""
    start, end, dictionary, _, size = where
    d = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[
        {"id": lzma.FILTER_LZMA2, "dict_size": min(dictionary, 1 << 30)}])
    try:
        out = d.decompress(memoryview(b)[start:end], size + 1)
    except lzma.LZMAError as e:
        raise ValueError(f"corrupt stream: {e}") from None
    if len(out) != size or not d.eof or d.unused_data:
        raise ValueError("corrupt stream: a block is not as long as it says")
    return out


# --------------------------------------------------------------- a whole stream

def z(b, codec: str = "lzma", kind: str | None = None) -> bytes:
    """Compress one stream. kind: what it holds (KINDS), for the settings that suit it.
    Streams are self-identifying (zlib / xz / DP4R magic)."""
    if codec == "v4":
        from . import native
        if native.available():
            if kind in ("diff", "scales") and len(b) >= 64 and (len(b) % 2 == 0):
                return native.rans_encode_split2(b)
            return native.rans_encode(b)
        return zlib.compress(b, 6)
    if codec == "zlib":
        return zlib.compress(b, 9)
    if codec != "lzma":
        raise ValueError(f"unknown codec {codec}")
    if not len(b):
        return _NOTHING
    if kind in ("mask", "codes"):
        c = _huffman(b)
        if c is not None:
            return c
    view = memoryview(b)
    if len(b) > BLOCK:
        return _xz_blocks(lambda i, j: view[i:j], len(b), kind)
    return _xz(b, _settings(kind, lambda i, j: view[i:j], len(b)))


def z_parts(get, total: int, codec: str = "lzma", kind: str | None = None) -> bytes:
    """z() of data that is computed a part at a time: get(start, stop), even numbers."""
    if codec == "v4":
        return z(get(0, total), codec, kind)
    if codec == "lzma" and total > BLOCK and BLOCK % 2 == 0 and kind not in ("mask", "codes"):
        return _xz_blocks(get, total, kind)
    if codec != "zlib":
        return z(get(0, total), codec, kind)
    c, step = zlib.compressobj(9), 1 << 20
    return b"".join([*(c.compress(get(i, min(i + step, total))) for i in range(0, total, step)),
                     c.flush()])


def unz(b: bytes, limit: int) -> bytes:
    """Decompress with an output cap (guards against decompression bombs)."""
    if b[:4] == _DP4S_MAGIC:
        from . import native
        if not native.available():
            raise ValueError("DP4S stream requires native deltapack v4 library")
        return native.rans_decode_split2(b, limit)
    if b[:4] == _DP4R_MAGIC:
        from . import native
        if not native.available():
            raise ValueError("DP4R stream requires native deltapack v4 library")
        return native.rans_decode(b, limit)
    if b[:6] == _XZ_MAGIC:
        parts = blocks(b)
        if parts:
            if parts[-1][3] + parts[-1][4] > limit:
                raise ValueError("stream larger than allowed")
            return b"".join(each(lambda p: _block(b, p), parts))
        d = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
        try:
            out = d.decompress(b, limit + 1)
        except lzma.LZMAError as e:
            raise ValueError(f"corrupt stream: {e}") from None
        if len(out) > limit:
            raise ValueError("stream larger than allowed")
        if not d.eof:
            raise ValueError("truncated stream")
        return out
    d = zlib.decompressobj()
    try:
        out = d.decompress(b, limit + 1)
    except zlib.error as e:
        raise ValueError(f"corrupt stream: {e}") from None
    if len(out) > limit or d.unconsumed_tail:
        raise ValueError("stream larger than allowed")
    if not d.eof:
        raise ValueError("truncated stream")
    return out


class Stream:
    """A compressed stream, read a part at a time, with the checks of unz()."""
    FEED = 1 << 16

    def __init__(self, b: bytes):
        self.b, self.at, self.xz = memoryview(b), 0, b[:6] == _XZ_MAGIC
        self._dp4r = b[:4] == _DP4R_MAGIC
        if self._dp4r:
            from . import native
            self._buf = memoryview(native.rans_decode(b, 1 << 31))
            self._pos = 0
            self.d = None
        else:
            self.d = lzma.LZMADecompressor(format=lzma.FORMAT_XZ) if self.xz else zlib.decompressobj()

    def read(self, n: int) -> bytes:
        """The next n bytes, or all that are left."""
        if self._dp4r:
            if n <= 0 or self._pos >= len(self._buf):
                return b""
            end = min(self._pos + n, len(self._buf))
            part = self._buf[self._pos:end].tobytes()
            self._pos = end
            return part
        out = []
        while n > 0 and not self.d.eof:
            if self.xz:
                feed = b"" if not self.d.needs_input else self._feed()
            else:
                feed = self.d.unconsumed_tail or self._feed()
            try:
                part = self.d.decompress(feed, n)
            except (lzma.LZMAError, zlib.error) as e:
                raise ValueError(f"corrupt stream: {e}") from None
            if not part and not len(feed) and not self.d.eof:
                raise ValueError("truncated stream")
            out.append(part)
            n -= len(part)
        return out[0] if len(out) == 1 else b"".join(out)

    def _feed(self):
        self.at += self.FEED
        return self.b[self.at - self.FEED:self.at]

    def end(self):
        """Nothing may be left."""
        if self.read(1):
            raise ValueError("stream larger than allowed")
