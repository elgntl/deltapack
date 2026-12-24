"""q4g base quantization and grid4 shared-grid deltas (SPEC §3). Normative."""
from __future__ import annotations

import hashlib
import lzma
import os
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

QMIN, QMAX = -8, 7


def mat(shape) -> tuple[int, int]:
    """Matrix view of a weight: [out, in, *kernel] -> [out, in*prod(kernel)] (SPEC §3.1).
    A 2-D tensor is its own view; conv kernels are flattened in row-major order."""
    return int(shape[0]), int(np.prod(shape[1:], dtype=np.int64))


def eligible(shape, dtype: str, group: int) -> bool:
    if dtype not in ("F32", "F16", "BF16") or len(shape) < 2 or shape[0] == 0:
        return False
    n = mat(shape)[1]
    return n > 0 and n % group == 0


def _groups(w: np.ndarray, group: int) -> np.ndarray:
    out, inn = w.shape
    return w.reshape(out, inn // group, group)


SCALE_RULE = "search"                                  # reference encoder since v1.6
SEARCH_DIVS = tuple(7 + 0.25 * i for i in range(9))    # 7, 7.25, ..., 9
_CHUNK = 1 << 22                                       # elements per search step (memory)


def scales_for(w32: np.ndarray, group: int, rule: str | None = None) -> np.ndarray:
    """Group scales [out, in/group], fp16 (SPEC §3.1). Decoding is q·s whatever the
    rule; the rule is the encoder's choice.
    amax7  (v1.0-1.5): s = amax / 7; codes use -7..7.
    search (v1.6):     s = -m / d for the group's signed extreme m and d in SEARCH_DIVS,
                       the one with the least squared error; codes use all of -8..7,
                       and s can be negative (as in GGML's Q4_0)."""
    rule = rule or SCALE_RULE
    if rule == "amax7":
        amax = np.abs(_groups(w32, group)).max(axis=2)
        s = (amax / np.float32(7)).astype(np.float16)
        s[s == 0] = np.float16(1)
        return s
    if rule != "search":
        raise ValueError(f"unknown scale rule {rule!r}")
    m, n = w32.shape
    out = np.empty((m, n // group), np.float16)
    rows = max(1, _CHUNK // max(n, 1))
    for i in range(0, m, rows):
        out[i:i + rows] = _search(w32[i:i + rows], group)
    return out


def _search(w32: np.ndarray, group: int) -> np.ndarray:
    g = _groups(np.asarray(w32, np.float32), group)
    idx = np.abs(g).argmax(axis=2)
    ext = np.take_along_axis(g, idx[..., None], 2)[..., 0]        # signed extreme
    best_s = best_e = None
    for d in SEARCH_DIVS:
        s = (ext / np.float32(-d)).astype(np.float16)
        s[s == 0] = np.float16(1)
        sf = s.astype(np.float32)[..., None]
        e = np.square(np.clip(np.rint(g / sf), QMIN, QMAX) * sf - g).sum(axis=2)
        if best_e is None:
            best_s, best_e = s, e
        else:
            better = e < best_e                                       # ties: earlier d
            best_s = np.where(better, s, best_s)
            best_e = np.where(better, e, best_e)
    return best_s


def codes_raw(w32: np.ndarray, s: np.ndarray, group: int) -> np.ndarray:
    g = _groups(w32, group)
    return np.rint(g / s.astype(np.float32)[..., None])  # fp32, unclipped


def quantize(w32: np.ndarray, group: int, rule: str | None = None):
    s = scales_for(w32, group, rule)
    q = np.clip(codes_raw(w32, s, group), QMIN, QMAX).astype(np.int8)
    return q.reshape(w32.shape), s


def dequant(q: np.ndarray, s: np.ndarray, group: int) -> np.ndarray:
    # int4 x fp16 is exact in fp32, so the only rounding is the fp16 cast.
    g = _groups(q.astype(np.float32), group) * s.astype(np.float32)[..., None]
    return g.reshape(q.shape).astype(np.float16)


def pack_nibbles(q: np.ndarray) -> bytes:
    u = (q.reshape(-1).astype(np.int16) + 8).astype(np.uint8)
    if u.size % 2:
        u = np.concatenate([u, np.zeros(1, np.uint8)])
    return (u[0::2] | (u[1::2] << 4)).tobytes()


def unpack_nibbles(b: bytes, shape) -> np.ndarray:
    p = np.frombuffer(b, np.uint8)
    u = np.empty(p.size * 2, np.uint8)
    u[0::2], u[1::2] = p & 0xF, p >> 4
    n = int(np.prod(shape))
    return (u[:n].astype(np.int16) - 8).astype(np.int8).reshape(shape)


def digest_q4g(shape, q: np.ndarray, s: np.ndarray, group: int) -> str:
    return digest_packed_q4g(shape, pack_nibbles(q), np.ascontiguousarray(s, dtype="<f2").tobytes(), group)


def digest_packed_q4g(shape, codes: bytes, scales: bytes, group: int) -> str:
    h = hashlib.sha256(b"q4g\0")
    h.update(repr((tuple(shape), group)).encode())
    h.update(codes)
    h.update(scales)
    return h.hexdigest()


def digest_raw(dtype: str, shape, data: bytes) -> str:
    h = hashlib.sha256(b"raw\0")
    h.update(repr((dtype, tuple(shape))).encode())
    h.update(data)
    return h.hexdigest()


# ---------- grid4: fine-tune quantized on the base's grid -------------------

ESC_LIMIT = 9    # codes up to this far from 0 are clipped to -8..7, not escaped (v1.6)
RESCALE = 0.9    # in a shrunken tensor, escape groups whose range is below this × the base's
SHRUNK = 0.95    # a tensor has shrunk when its median range ratio to the base is below this
OWN_ESCAPE = 0.8  # escape a group when its own scale's error is below this × the base grid's


def grid_plan(sB: np.ndarray, f32: np.ndarray, group: int, rescale: float | None = None,
              qB: np.ndarray | None = None, own_escape: float | None = None):
    """Escape groups and the scale map the fine-tune is coded on: base scales,
    except escape groups, which get their own scale (rule of §3.1). A group escapes
    when a code lands beyond ±ESC_LIMIT, the reach of the base grid itself (the
    search rule's scales cover values up to 9 steps from 0 and clip them to -8..7,
    and a fine-tune's codes there are clipped the same way), or
    (encoder choices, v1.6) when its range
    (max |w|) is below `rescale` × the base group's range in a tensor whose weights
    shrank as a whole (median ratio below SHRUNK), e.g. a later training checkpoint.
    The base range is max|qB|·|s| (7·|s| if qB is not given)."""
    rescale = RESCALE if rescale is None else rescale
    raw = codes_raw(f32, sB, group)
    esc = (np.abs(raw) > ESC_LIMIT).any(axis=2)              # [out, ng]
    if rescale > 0:
        own = np.abs(_groups(f32, group)).max(axis=2)
        qmax = (np.abs(_groups(qB.reshape(f32.shape), group)).max(axis=2).astype(np.float32)
                if qB is not None else np.float32(7))
        base = qmax * np.abs(sB.astype(np.float32))
        ratio = np.divide(own, base, out=np.ones_like(own), where=base > 0)
        if np.median(ratio) < SHRUNK:
            esc |= ratio < np.float32(rescale)
    own_escape = OWN_ESCAPE if own_escape is None else own_escape
    sF = None
    if own_escape > 0:
        g = _groups(f32, group)
        sF = scales_for(f32, group)
        err = lambda s_: np.square(np.clip(np.rint(g / s_.astype(np.float32)[..., None]),
                                           QMIN, QMAX) * s_.astype(np.float32)[..., None] - g).sum(axis=2)
        esc |= err(sF) < np.float32(own_escape) * err(sB)
    smap = sB.copy()
    if esc.any():
        if sF is not None:
            smap[esc] = sF[esc]
        else:
            fg = _groups(f32, group)[esc]                    # [n_esc, group]
            smap[esc] = scales_for(fg, group).reshape(-1)
    return esc, smap


MAX_PUSH = 0.1         # moved_codes: a weight is pushed by at most this part of a step
MIN_MOVED = 4096       # ... and only if this many weights changed, to know where they sit
MOVE_PIECE = 1 << 18   # weights per piece of work (speed only)
_PUSH_BINS = 4096


def moved_codes(b32: np.ndarray, f32: np.ndarray, qB: np.ndarray, sB: np.ndarray, plan,
                group: int) -> np.ndarray | None:
    """Codes for a fine-tune `f32` of the weights `b32` that have the codes `qB`, such that
    the change arrives in full on average (SPEC §3.2, v1.13).

    The scales were chosen to fit b32, so fewer of its weights sit near a rounding edge than
    chance would have. A small move then rarely crosses one, and rounding f32 to the nearest
    code loses about 40% of the change. Here a move of u steps is stretched to the distance
    within which the share u of the changed weights' edges lies. That adds a few hundredths
    of a step to a small move and next to nothing to one of half a step.

    None: too few weights changed, or qB aren't the nearest codes (a calibrated base pack)."""
    if b32.shape != f32.shape:
        raise ValueError(f"original weights have shape {b32.shape}, fine-tune {f32.shape}")
    esc, smap = plan
    rows = max(1, MOVE_PIECE // max(f32.shape[1], 1))
    pieces = [slice(i, i + rows) for i in range(0, len(f32), rows)]
    n = _PUSH_BINS

    def place(p):
        """Of each weight: the original's place in steps, its code, whether it changed
        (outside escape groups, which have scales of their own), and the scales."""
        s = sB[p].astype(np.float32)[..., None]
        b, f, q = _groups(b32[p], group), _groups(f32[p], group), _groups(qB[p], group)
        return b / s, q, (f != b) & ~esc[p][..., None], b, f, s

    def count(p):
        x, q, moved, *_ = place(p)
        e = x - q
        # Beyond the last code is normal; far beyond another edge means not the nearest code.
        stray = moved & (np.abs(e) > 0.5 + MAX_PUSH + 1e-3) & np.where(e > 0, q < QMAX, q > QMIN)
        moved &= np.abs(e) <= 0.5
        seen = np.zeros(n, np.int64)
        for edge in (0.5 - e)[moved & (q < QMAX)], (0.5 + e)[moved & (q > QMIN)]:
            seen += np.bincount(np.minimum((edge * n).astype(np.int64), n - 1), minlength=n)
        return seen, int(np.count_nonzero(stray))

    def code(p):
        x, q, moved, b, f, s = place(p)
        # A parent made with this rule has codes slightly past the nearest: its weights count
        # as sitting on the edge they were pushed over.
        e = x - q
        past = (np.abs(e) > 0.5) & np.where(e > 0, q < QMAX, q > QMIN)
        if past.any():
            x = np.where(past, q + np.clip(e, -0.5, 0.5), x)
        t = (f - b) / s
        u = np.abs(t)
        whole = np.floor(u)
        part = u - whole
        far = np.interp(part, share, dist).astype(np.float32)
        far = whole + np.clip(far, part - np.float32(MAX_PUSH), part + np.float32(MAX_PUSH))
        c = np.where(moved, np.clip(np.rint(x + np.copysign(far, t)), QMIN, QMAX), q)
        if esc[p].any():
            own = np.clip(codes_raw(f32[p], smap[p], group), QMIN, QMAX)
            c = np.where(esc[p][..., None], own, c)
        out[p] = c.reshape(out[p].shape)

    out = np.empty(f32.shape, np.int8)
    with ThreadPoolExecutor(min(cores(), XZ_THREADS, max(len(pieces), 1))) as pool:
        counts = list(pool.map(count, pieces))          # numpy works outside Python's lock
        seen = sum((c for c, _ in counts), np.zeros(n, np.int64))
        total = int(seen.sum())                         # about two edges per weight
        if total < 2 * MIN_MOVED or sum(k for _, k in counts) > 0.0005 * total:
            return None
        share = np.concatenate([[0], np.cumsum(seen)]) / total
        dist = np.linspace(0, 1, n + 1)
        list(pool.map(code, pieces))
    return out


MERGE_FAIR = 0.05      # merged_codes: a delta's change may come out this much too small or big


def shared_steps(y: np.ndarray, first: int = 0) -> tuple[np.ndarray, int]:
    """Whole numbers for `y`, right on average: 2.25 becomes 3 in a quarter of the cases and
    2 in the others, spread evenly. Whole values stay. Also returns how many values were not
    whole; `first` is that count so far, for a tensor done in parts."""
    out = np.rint(y)
    part = np.abs(y - out) > 1e-3
    v = y[part]
    low = np.floor(v)
    # Multiples of the golden ratio fill 0..1 evenly, whatever part of them is looked at.
    at = np.arange(first, first + v.size, dtype=np.uint64).astype(np.uint32) * np.uint32(2654435769)
    out[part] = low + (at.astype(np.float32) / np.float32(2**32) < v - low)
    return out, v.size


def merged_codes(w: np.ndarray, parts: list, sB: np.ndarray, plan, own: np.ndarray,
                 group: int) -> np.ndarray:
    """Codes for merged weights `w` = parent + Σ `parts`, one part per delta (SPEC §4.6,
    v1.14). The parent sits on whole steps. So do most changes of a grid4 delta: at strength
    0.75 they all are 3/4 of a step, which rounds to a whole one, and at 0.25 to none. A
    low-rank change of a few hundredths of a step is rounded away everywhere.
    So: round to the nearest code where that is fair to every part, else shared_steps.
    Decided for two kinds of groups apart: those on the base's scale throughout, and those
    that have a scale of their own in the merge or in a delta (`own`), whose values can be
    anywhere between two codes."""
    esc, smap = plan
    own = (own | esc).astype(np.intp)
    rows = max(1, _CHUNK // max(w.shape[1], 1))
    pieces = [slice(i, i + rows) for i in range(0, len(w), rows)]
    off, size = np.zeros((2, len(parts))), np.zeros((2, len(parts)))
    for p in pieces:
        s = smap[p].astype(np.float32)[..., None]
        y = _groups(w[p], group) / s
        e = (np.rint(y) - y) * s
        for i, part in enumerate(parts):
            t = _groups(part[p], group)
            for total, x in ((off, e * t), (size, t * t)):
                total[:, i] += np.bincount(own[p].ravel(), x.sum(axis=2, dtype=np.float64).ravel(), 2)
    share = (np.abs(off) > MERGE_FAIR * size).any(axis=1)
    out, done = np.empty(w.shape, np.int8), 0
    for p in pieces:
        y = _groups(w[p], group) / smap[p].astype(np.float32)[..., None]
        c, here = np.rint(y), share[own[p]]
        if here.any():
            c[here], n = shared_steps(y[here], done)
            done += n
        out[p] = np.clip(c, QMIN, QMAX).reshape(out[p].shape)
    return out


def grid_encode(qB: np.ndarray, sB: np.ndarray, f32: np.ndarray, group: int,
                qF: np.ndarray | None = None, plan=None, codec: str = "lzma",
                src: np.ndarray | None = None) -> dict:
    """Return compressed streams for ΔQ = codes(F on base grid) − qB.
    qF/plan: codes chosen by a calibrated encoder on grid_plan's scale map.
    src: the original weights that qB are the codes of, for moved_codes.
    With neither, round to nearest."""
    esc, smap = plan = plan if plan is not None else grid_plan(sB, f32, group, qB=qB)
    if qF is None and src is not None:
        qF = moved_codes(src, f32, qB, sB, plan, group)
    if qF is None:
        qF = np.clip(codes_raw(f32, smap, group), QMIN, QMAX).astype(np.int8)
    qFg = _groups(qF.reshape(f32.shape), group)
    dq = (qFg.astype(np.int16) - _groups(qB, group).astype(np.int16)).astype(np.int8)
    dq[esc] = 0
    flat = dq.reshape(-1)
    nz = flat != 0
    esc_idx = np.flatnonzero(esc.reshape(-1)).astype("<i4")
    if esc_idx.size:
        esc_s = smap.reshape(-1)[esc_idx].astype("<f2")
        esc_q = pack_nibbles(qFg.reshape(-1, group)[esc_idx])
    else:
        esc_s, esc_q = np.zeros(0, "<f2"), b""
    c = lambda b: z(b, codec)
    return {
        "mask": c(np.packbits(nz).tobytes()),
        "vals": c(flat[nz].tobytes()),
        "esc_idx": c(esc_idx.tobytes()),
        "esc_scale": c(esc_s.tobytes()),
        "esc_codes": c(esc_q),
    }


CODECS = ("zlib", "lzma")
_XZ_MAGIC = b"\xfd7zXZ\x00"
_LZMA_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]
XZ_BLOCK = 8 << 20     # longer streams are compressed in blocks of this size (encoder only)
XZ_THREADS = 8         # at most: each needs about 95 MB


def cores() -> int:
    """CPU cores this process may use."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except AttributeError:                                 # macOS, Windows
        return os.cpu_count() or 1


def _varint(n: int) -> bytes:
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    return bytes(out) + bytes([n])


def _xz_blocks(b: bytes) -> bytes:
    """One xz stream of independently compressed blocks, which any xz reader accepts. The
    bytes depend only on the data, not on the number of cores."""
    filters = [dict(_LZMA_FILTERS[0], dict_size=XZ_BLOCK)]
    view = memoryview(b)

    def one(i):
        part = view[i:i + XZ_BLOCK]
        c = lzma.compress(part, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE, filters=filters)
        # header (12 bytes), one block, index, footer (12: CRC32, index size, flags, "YZ")
        block_end = len(c) - 12 - 4 * (int.from_bytes(c[-8:-4], "little") + 1)
        # The index has the block's size without its padding, then the data's size.
        size, shift, at = 0, 0, block_end + 2
        while True:
            size |= (c[at] & 127) << shift
            shift, at = shift + 7, at + 1
            if c[at - 1] < 128:
                break
        return c[:12], c[12:block_end], _varint(size) + _varint(len(part)), c[-4:-2]

    starts = range(0, len(b), XZ_BLOCK)
    with ThreadPoolExecutor(min(cores(), XZ_THREADS, len(starts))) as pool:
        parts = list(pool.map(one, starts))                # lzma works outside Python's lock
    crc = lambda x: zlib.crc32(x).to_bytes(4, "little")
    index = b"\0" + _varint(len(parts)) + b"".join(p[2] for p in parts)
    index += bytes(-len(index) % 4)
    tail = (len(index) // 4).to_bytes(4, "little") + parts[0][3]
    return b"".join([parts[0][0], *(p[1] for p in parts), index, crc(index),
                     crc(tail), tail, b"YZ"])


def z(b: bytes, codec: str = "lzma") -> bytes:
    """Compress one stream. Streams are self-identifying (zlib / xz magic)."""
    if codec == "zlib":
        return zlib.compress(b, 9)
    if codec == "lzma" and len(b) > XZ_BLOCK:
        return _xz_blocks(b)
    if codec == "lzma":
        return lzma.compress(b, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE,
                             filters=_LZMA_FILTERS)
    raise ValueError(f"unknown codec {codec}")


def unz(b: bytes, limit: int) -> bytes:
    """Decompress with an output cap (guards against decompression bombs)."""
    if b[:6] == _XZ_MAGIC:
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


def grid_apply(qB: np.ndarray, sB: np.ndarray, streams: dict, group: int):
    out, inn = qB.shape
    n, ng = qB.size, sB.size
    nz = np.unpackbits(np.frombuffer(unz(streams["mask"], (n + 7) // 8), np.uint8))
    if nz.size < n:
        raise ValueError("mask too short")
    nz = nz[:n].astype(bool)
    vals = np.frombuffer(unz(streams["vals"], n), np.int8)
    if vals.size != int(nz.sum()):
        raise ValueError("value count does not match mask")
    q = qB.reshape(-1).astype(np.int16)
    q[nz] += vals
    if q.min() < QMIN or q.max() > QMAX:
        raise ValueError("applied code out of range")
    q = q.astype(np.int8).reshape(out, inn // group, group)
    s = sB.copy()
    esc_idx = np.frombuffer(unz(streams["esc_idx"], 4 * ng), "<i4")
    if esc_idx.size:
        if esc_idx.min() < 0 or esc_idx.max() >= s.size:
            raise ValueError("escape index out of range")
        es = np.frombuffer(unz(streams["esc_scale"], 2 * ng), "<f2")
        ecb = unz(streams["esc_codes"], (esc_idx.size * group + 1) // 2)
        if es.size != esc_idx.size or len(ecb) != (esc_idx.size * group + 1) // 2:
            raise ValueError("escape stream size mismatch")
        eq = unpack_nibbles(ecb, (esc_idx.size, group))
        q.reshape(-1, group)[esc_idx] = eq
        s.reshape(-1)[esc_idx] = es
    return q.reshape(out, inn), s


# ---------- q8g: 8-bit tensors (the output layer, v1.7) -----------------------
# int8 codes in -127..127 and one fp16 scale per group of Q8_GROUP along the input
# dim: s = amax/127, q = rint(w / s). Decode fp16(fp32(q)·fp32(s)), as q4g. A group
# of 32 with this rule is exactly GGML's Q8_0 block.

Q8_GROUP = 32
Q8MAX = 127


def quantize8(w32: np.ndarray):
    g = _groups(np.asarray(w32, np.float32), Q8_GROUP)
    s = (np.abs(g).max(axis=2) / np.float32(Q8MAX)).astype(np.float16)
    s[s == 0] = np.float16(1)
    q = np.clip(np.rint(g / s.astype(np.float32)[..., None]), -Q8MAX, Q8MAX).astype(np.int8)
    return q.reshape(w32.shape), s


def digest_q8g(shape, q: np.ndarray, s: np.ndarray) -> str:
    h = hashlib.sha256(b"q8g\0")
    h.update(repr((tuple(shape), Q8_GROUP)).encode())
    h.update(np.ascontiguousarray(q, np.int8).tobytes())
    h.update(np.ascontiguousarray(s, dtype="<f2").tobytes())
    return h.hexdigest()


def unpack_q8(codes: bytes, scales: bytes, shape):
    m, k = shape
    q = np.frombuffer(codes, np.int8)
    s = np.frombuffer(scales, "<f2")
    if q.size != m * k or s.size != m * (k // Q8_GROUP) or k % Q8_GROUP:
        raise ValueError("q8g stream size mismatch")
    if q.size and q.min() < -Q8MAX:
        raise ValueError("q8g code out of range")
    return q.reshape(m, k), s.reshape(m, k // Q8_GROUP)


GRID8_STEP = 1         # code differences are rounded to multiples of this (encoder only)
GRID8_LIMIT = Q8MAX    # a group escapes when a code would land beyond this (clipped to ±127)


def grid8_encode(qB: np.ndarray, sB: np.ndarray, f32: np.ndarray, codec: str = "lzma",
                 step: int | None = None, limit: int | None = None,
                 share: bool = False) -> dict:
    """grid4's 8-bit twin: the fine-tune coded on the base's q8g scales, stored as
    code differences (int16, compressed). A group escapes, with its own scale and
    codes, when a code would land beyond ±127, or when it shrank below RESCALE × the
    base group's range in a tensor that shrank as a whole (as grid4).
    share: f32 is a merge, use shared_steps."""
    G = Q8_GROUP
    step = GRID8_STEP if step is None else int(step)
    limit = GRID8_LIMIT if limit is None else int(limit)
    raw = codes_raw(f32, sB, G)
    esc = (np.abs(raw) > limit).any(axis=2)
    own = np.abs(_groups(f32, G)).max(axis=2)
    base = np.abs(_groups(qB, G)).max(axis=2).astype(np.float32) * np.abs(sB.astype(np.float32))
    # An all-zero group uses a placeholder scale of 1. Give it a real scale
    # as soon as the target needs nonzero weights.
    esc |= (base == 0) & (own > 0)
    ratio = np.divide(own, base, out=np.ones_like(own), where=base > 0)
    if np.median(ratio) < SHRUNK:
        esc |= ratio < np.float32(RESCALE)
    gB = _groups(qB, G).astype(np.int16)
    if share:
        dq = _groups(f32, G) / sB.astype(np.float32)[..., None] - gB
        dq[esc] = 0
        dq = (step * shared_steps(dq / step)[0]).astype(np.int16)
        dq = np.clip(gB + dq, -Q8MAX, Q8MAX) - gB
    else:
        dq = np.clip(raw, -Q8MAX, Q8MAX).astype(np.int16) - gB
        if step > 1:                   # coarser: fewer distinct differences to store
            dq = (step * np.rint(dq / step)).astype(np.int16)
            dq = np.clip(gB + dq, -Q8MAX, Q8MAX) - gB
    dq[esc] = 0
    esc_idx = np.flatnonzero(esc.reshape(-1)).astype("<i4")
    if esc_idx.size:
        eq, es = quantize8(_groups(f32, G).reshape(-1, G)[esc_idx])
        es = es.reshape(-1).astype("<f2")
    else:
        eq, es = np.zeros((0, G), np.int8), np.zeros(0, "<f2")
    c = lambda b: z(b, codec)
    return {"diff": c(dq.astype("<i2").tobytes()), "esc_idx": c(esc_idx.tobytes()),
            "esc_scale": c(es.tobytes()), "esc_codes": c(eq.tobytes())}


GRID8_KEYS = ("diff", "esc_idx", "esc_scale", "esc_codes")


def grid8_apply(qB: np.ndarray, sB: np.ndarray, streams: dict):
    G = Q8_GROUP
    n, ng = qB.size, sB.size
    dq = np.frombuffer(unz(streams["diff"], 2 * n), "<i2")
    if dq.size != n:
        raise ValueError("diff stream size mismatch")
    q = qB.reshape(-1).astype(np.int16) + dq
    if q.min() < -Q8MAX or q.max() > Q8MAX:
        raise ValueError("applied code out of range")
    q = q.astype(np.int8).reshape(-1, G)
    s = sB.copy()
    esc_idx = np.frombuffer(unz(streams["esc_idx"], 4 * ng), "<i4")
    if esc_idx.size:
        if esc_idx.min() < 0 or esc_idx.max() >= ng:
            raise ValueError("escape index out of range")
        es = np.frombuffer(unz(streams["esc_scale"], 2 * ng), "<f2")
        eq = np.frombuffer(unz(streams["esc_codes"], esc_idx.size * G), np.int8)
        if es.size != esc_idx.size or eq.size != esc_idx.size * G or eq.min() < -Q8MAX:
            raise ValueError("escape stream size mismatch")
        q[esc_idx] = eq.reshape(-1, G)
        s.reshape(-1)[esc_idx] = es
    return q.reshape(qB.shape), s
