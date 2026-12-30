"""q4g base quantization and grid4 shared-grid deltas (SPEC §3). Normative."""
from __future__ import annotations

import hashlib

import numpy as np

from . import gpu, native
from .st import bytes_of
from .streams import CODECS, Stream, _block, blocks, unz, z, z_parts  # noqa: F401 (used as Q.unz, ...)
from .work import at, each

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


# Matrices are worked through a few rows at a time, so what is computed on the way needs
# next to no memory, however large the matrix. Weights may be an fp32 array or st.Rows,
# which converts a tensor's rows from the file as they are asked for.
PIECE = 1 << 18        # weights at a time on each core (speed and memory only)


def pieces(shape, size: int | None = None) -> list[slice]:
    """A matrix's rows, in slices of about `size` weights."""
    rows = max(1, (size or PIECE) // max(shape[1], 1))
    return [slice(i, min(i + rows, shape[0])) for i in range(0, shape[0], rows)]


def _work(one, shape, group: int, kernel, parts=None) -> list:
    """[one(p)] for a matrix's rows on all cores, or kernel(card, p) on the graphics card."""
    done = gpu.run(kernel, shape, group)
    return each(one, parts or pieces(shape)) if done is None else done


def spans(n: int) -> list[slice]:
    """0..n in slices of about PIECE that begin at multiples of 8."""
    step = max(8, PIECE & ~7)
    return [slice(i, min(i + step, n)) for i in range(0, n, step)]


SCALE_RULE = "search"                                  # reference encoder since v1.6
SEARCH_DIVS = tuple(7 + 0.25 * i for i in range(9))    # 7, 7.25, ..., 9
_CHUNK = 1 << 22                                       # elements per merging step (memory)


def scales_for(w32: np.ndarray, group: int, rule: str | None = None) -> np.ndarray:
    """Group scales [out, in/group], fp16 (SPEC §3.1). Decoding is q·s whatever the
    rule; the rule is the encoder's choice.
    amax7  (v1.0-1.5): s = amax / 7; codes use -7..7.
    search (v1.6):     s = -m / d for the group's signed extreme m and d in SEARCH_DIVS,
                       the one with the least squared error; codes use all of -8..7,
                       and s can be negative (as in GGML's Q4_0)."""
    rule = _rule(rule)
    m, n = w32.shape
    out = np.empty((m, n // group), np.float16)

    def one(p):
        out[p] = _scales(w32[p], group, rule)

    if rule == "search":
        _work(one, w32.shape, group, lambda c, p: c.scales(w32, out, group, p))
    else:
        each(one, pieces(w32.shape))
    return out


def _rule(rule: str | None) -> str:
    rule = rule or SCALE_RULE
    if rule not in ("amax7", "search"):
        raise ValueError(f"unknown scale rule {rule!r}")
    return rule


def _scales(w32: np.ndarray, group: int, rule: str) -> np.ndarray:
    if rule == "search":
        return _search(w32, group)[0]
    s = (np.abs(_groups(w32, group)).max(axis=2) / np.float32(7)).astype(np.float16)
    s[s == 0] = np.float16(1)
    return s


def _search(w32: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray]:
    """(scales, the squared error of each group with them)"""
    g = _groups(np.asarray(w32, np.float32), group)
    x = np.abs(g)                                 # all steps work in this one array
    ext = np.take_along_axis(g, x.argmax(axis=2)[..., None], 2)[..., 0]     # signed extreme
    best_s = best_e = None
    for d in SEARCH_DIVS:
        s = (ext / np.float32(-d)).astype(np.float16)
        s[s == 0] = np.float16(1)
        sf = s.astype(np.float32)[..., None]
        np.rint(np.divide(g, sf, out=x), out=x)
        np.clip(x, QMIN, QMAX, out=x)
        x *= sf
        x -= g
        e = np.square(x, out=x).sum(axis=2)
        if best_e is None:
            best_s, best_e = s, e
        else:
            better = e < best_e                                       # ties: earlier d
            np.copyto(best_s, s, where=better)
            np.copyto(best_e, e, where=better)
    return best_s, best_e


def codes_raw(w32: np.ndarray, s: np.ndarray, group: int) -> np.ndarray:
    g = _groups(w32, group)
    return np.rint(g / s.astype(np.float32)[..., None])  # fp32, unclipped


def quantize(w32: np.ndarray, group: int, rule: str | None = None):
    rule = _rule(rule)
    at("rounding", 0.95)
    if rule == "search" and isinstance(w32, np.ndarray) and w32.dtype == np.float32 and native.available():
        res = native.quantize_q4g_search(w32, group)
        if res is not None:
            return res
    q, s = np.empty(w32.shape, np.int8), np.empty((w32.shape[0], w32.shape[1] // group), np.float16)

    def one(p):
        w = w32[p]
        s[p] = _scales(w, group, rule)
        q[p] = np.clip(codes_raw(w, s[p], group), QMIN, QMAX).reshape(w.shape)

    if rule == "search":
        _work(one, w32.shape, group, lambda c, p: c.quantize(w32, q, s, group, p))
    else:
        each(one, pieces(w32.shape))
    return q, s


def nearest(w32: np.ndarray, s: np.ndarray, group: int) -> np.ndarray:
    """The 4-bit code nearest to each weight on the scales s."""
    q = np.empty(w32.shape, np.int8)

    def one(p):
        q[p] = np.clip(codes_raw(w32[p], s[p], group), QMIN, QMAX).reshape(q[p].shape)

    _work(one, w32.shape, group, lambda c, p: c.nearest(w32, s, q, group, p))
    return q


def dequant(q: np.ndarray, s: np.ndarray, group: int) -> np.ndarray:
    # int4 x fp16 is exact in fp32, so the only rounding is the fp16 cast.
    m = mat(q.shape)
    if native.available():
        res = native.dequant_q4g(q.reshape(m), s.reshape(m[0], -1), group)
        if res is not None:
            return res.reshape(q.shape)
    out, codes, scales = np.empty(m, np.float16), q.reshape(m), s.reshape(m[0], -1)

    def one(p):
        g = _groups(codes[p].astype(np.float32), group) * scales[p].astype(np.float32)[..., None]
        out[p] = g.reshape(out[p].shape)

    each(one, pieces(m))
    return out.reshape(q.shape)


def pack_nibbles(q: np.ndarray) -> bytes:
    q = q.reshape(-1)
    out = np.zeros((q.size + 1) // 2, np.uint8)

    def one(p):
        u = (q[p].astype(np.int16) + 8).astype(np.uint8)
        low, high = u[0::2], u[1::2]
        to = out[p.start // 2:]
        to[:low.size] = low
        to[:high.size] |= high << 4

    each(one, spans(q.size))
    return out.tobytes()


def unpack_nibbles(b: bytes, shape) -> np.ndarray:
    p = np.frombuffer(b, np.uint8)
    u = np.empty(p.size * 2, np.uint8)

    def one(i):
        x, to = p[i], u[2 * i.start:2 * i.stop]
        to[0::2] = x & 0xF
        to[1::2] = x >> 4
        to -= 8                                              # as int8: -8..7

    each(one, spans(p.size))
    return u[:int(np.prod(shape))].view(np.int8).reshape(shape)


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
    own_escape = OWN_ESCAPE if own_escape is None else own_escape
    m, n = f32.shape
    esc = np.empty((m, n // group), bool)                    # [out, ng]
    ratio = np.ones((m, n // group), np.float32) if rescale > 0 else None
    sF = np.empty((m, n // group), np.float16) if own_escape > 0 else None
    if qB is not None:
        qB = qB.reshape(f32.shape)

    def one(p):
        f = f32[p]
        g, s = _groups(f, group), sB[p].astype(np.float32)
        esc[p] = (np.abs(np.rint(g / s[..., None])) > ESC_LIMIT).any(axis=2)
        if ratio is not None:
            own = np.abs(g).max(axis=2)
            qmax = (np.abs(_groups(qB[p], group)).max(axis=2).astype(np.float32)
                    if qB is not None else np.float32(7))
            base = qmax * np.abs(s)
            np.divide(own, base, out=ratio[p], where=base > 0)
        if sF is not None:
            sF[p], least = _search(f, group)
            s = s[..., None]
            err = np.square(np.clip(np.rint(g / s), QMIN, QMAX) * s - g).sum(axis=2)
            esc[p] |= least < np.float32(own_escape) * err

    parts = pieces(f32.shape)
    _work(one, f32.shape, group, lambda c, p: c.plan(
        f32, sB, qB, esc, ratio, sF, ESC_LIMIT, own_escape, group, p))
    if ratio is not None and np.median(ratio) < SHRUNK:
        esc |= ratio < np.float32(rescale)
    smap = sB.copy()
    if sF is not None:
        smap[esc] = sF[esc]
    else:
        for p in parts:
            if esc[p].any():
                fg = _groups(f32[p], group)[esc[p]]          # [n_esc, group]
                smap[p][esc[p]] = _scales(fg, group, SCALE_RULE).reshape(-1)
    return esc, smap


MAX_PUSH = 0.1         # moved_codes: a weight is pushed by at most this part of a step
MIN_MOVED = 4096       # ... and only if this many weights changed, to know where they sit
MOVE_PIECE = 1 << 18   # weights per piece of work (speed only)
_PUSH_BINS = 4096


class _Curve:
    """np.interp(x, xp, fp).astype(np.float32) for many x from 0 to 1 (and not 1), where xp goes
    from 0 to 1: the same numbers, but a table says between which two points each x lies."""
    CELLS = 1 << 15

    def __init__(self, xp: np.ndarray, fp: np.ndarray):
        new = xp[1:] > xp[:-1]                       # several points at one place: the first is
        first = np.flatnonzero(np.r_[True, new])     # where the line before it ends, and the
        last = np.flatnonzero(np.r_[new, True])      # last where the next one begins
        self.x, self.y = xp[last], fp[last]
        self.slope = np.r_[(fp[first[1:]] - self.y[:-1]) / (self.x[1:] - self.x[:-1]), 0]
        self.next = np.r_[self.x[1:], np.inf]
        edges = np.arange(self.CELLS + 1) / self.CELLS
        self.at = np.searchsorted(self.x, edges[:-1], "right") - 1
        inside = np.searchsorted(self.x, edges[1:], "left") - 1 - self.at
        self.search = inside > 1                     # cells with several points in them

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):          # nan stays nan
            cell = (x * np.float32(self.CELLS)).astype(np.int64)
        i, x = self.at.take(cell, mode="clip"), x.astype(np.float64)
        i += x >= self.next.take(i)
        hard = self.search.take(cell, mode="clip")
        if hard.any():
            i[hard] = np.searchsorted(self.x, x[hard], "right") - 1
        x -= self.x.take(i)
        x *= self.slope.take(i)
        x += self.y.take(i)
        return x.astype(np.float32)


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
    parts = pieces(f32.shape, min(MOVE_PIECE, PIECE))
    beyond = 0.5 + MAX_PUSH + 1e-3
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
        stray = moved & (np.abs(e) > beyond) & np.where(e > 0, q < QMAX, q > QMIN)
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
        far = curve(part)
        far = whole + np.clip(far, part - np.float32(MAX_PUSH), part + np.float32(MAX_PUSH))
        c = np.where(moved, np.clip(np.rint(x + np.copysign(far, t)), QMIN, QMAX), q)
        if esc[p].any():
            own = np.clip(codes_raw(f32[p], smap[p], group), QMIN, QMAX)
            c = np.where(esc[p][..., None], own, c)
        out[p] = c.reshape(out[p].shape)

    seen, stray = np.zeros(n, np.int64), 0
    found = gpu.run(lambda c, p: c.moved(b32, f32, qB, sB, esc, beyond, n, group, p), f32.shape, group)
    for a in range(0, len(parts) if found is None else 1, 64):         # a count is 32 KB
        for c, k in found or each(count, parts[a:a + 64]):
            seen += c
            stray += k
    total = int(seen.sum())                             # about two edges per weight
    if total < 2 * MIN_MOVED or stray > 0.0005 * total:
        return None
    share = np.concatenate([[0], np.cumsum(seen)]) / total
    curve = _Curve(share, np.linspace(0, 1, n + 1))
    out = np.empty(f32.shape, np.int8)
    _work(code, f32.shape, group, lambda c, p: c.moved_codes(
        b32, f32, qB, sB, esc, smap, share, MAX_PUSH, out, group, p), parts)
    return out


MERGE_FAIR = 0.05      # merged_codes: a delta's change may come out this much too small or big


def _not_whole(y: np.ndarray, whole: np.ndarray) -> np.ndarray:
    return np.abs(y - whole) > 1e-3


def shared_steps(y: np.ndarray, first: int = 0) -> tuple[np.ndarray, int]:
    """Whole numbers for `y`, right on average: 2.25 becomes 3 in a quarter of the cases and
    2 in the others, spread evenly. Whole values stay. Also returns how many values were not
    whole; `first` is that count so far, for a tensor done in parts."""
    out = np.rint(y)
    part = _not_whole(y, out)
    v = y[part]
    low = np.floor(v)
    # Multiples of the golden ratio fill 0..1 evenly, whatever part of them is looked at.
    spot = np.arange(first, first + v.size, dtype=np.uint64).astype(np.uint32) * np.uint32(2654435769)
    out[part] = low + (spot.astype(np.float32) / np.float32(2**32) < v - low)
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
    parts_of = pieces(w.shape)
    steps = lambda p: _groups(w[p], group) / smap[p].astype(np.float32)[..., None]

    def error(p):
        """How far off the nearest codes are along each part, and how large the part is."""
        off, size = np.zeros((2, len(parts))), np.zeros((2, len(parts)))
        y = steps(p)
        e = (np.rint(y) - y) * smap[p].astype(np.float32)[..., None]
        for i, part in enumerate(parts):
            t = _groups(part[p], group)
            for total, x in ((off, e * t), (size, t * t)):
                total[:, i] = np.bincount(own[p].ravel(), x.sum(axis=2, dtype=np.float64).ravel(), 2)
        return off, size

    off, size = (sum(x) for x in zip(*_work(
        error, w.shape, group, lambda c, p: c.merge_error(w, parts, smap, own, group, p))))
    if (np.abs(np.abs(off) - MERGE_FAIR * size) < 1e-6 * size).any():
        # so close that the order in which it is added up may decide: always the same one
        off, size = (sum(x) for x in zip(*each(error, parts_of)))
    share = (np.abs(off) > MERGE_FAIR * size).any(axis=1)
    out, first = np.empty(w.shape, np.int8), [0] * len(parts_of)
    done = [0]
    if gpu.run(lambda c, p: c.merge_codes(w, smap, own, share, done, out, group, p),
               w.shape, group) is not None:
        return out
    if share.any():                                  # shared_steps counts on from piece to piece
        def count(p):
            y = steps(p)[share[own[p]]]
            return np.count_nonzero(_not_whole(y, np.rint(y)))

        first = np.cumsum([0, *each(count, parts_of)])[:-1].tolist()

    def code(todo):
        p, done = todo
        y = steps(p)
        c, here = np.rint(y), share[own[p]]
        if here.any():
            c[here], _ = shared_steps(y[here], done)
        out[p] = np.clip(c, QMIN, QMAX).reshape(out[p].shape)

    each(code, list(zip(parts_of, first)))
    return out


def grid_encode(qB: np.ndarray, sB: np.ndarray, f32: np.ndarray, group: int,
                qF: np.ndarray | None = None, plan=None, codec: str = "lzma",
                src: np.ndarray | None = None) -> dict:
    """Return compressed streams for ΔQ = codes(F on base grid) − qB.
    qF/plan: codes chosen by a calibrated encoder on grid_plan's scale map.
    src: the original weights that qB are the codes of, for moved_codes.
    With neither, round to nearest."""
    if plan is None:
        at("comparing", 0.4)
        plan = grid_plan(sB, f32, group, qB=qB)
    esc, smap = plan
    dq = None                                    # qF, then what is left of it, in place
    at("choosing codes", 0.6)
    if qF is None and src is not None:
        dq = qF = moved_codes(src, f32, qB, sB, plan, group)
    if qF is None:
        dq = qF = nearest(f32, smap, group)
    if dq is None:
        dq = np.empty(f32.shape, np.int8)        # the caller keeps qF
    qF = qF.reshape(f32.shape)
    parts = pieces(f32.shape)
    count = [np.count_nonzero(esc[p]) for p in parts]
    first = dict(zip((p.start for p in parts), np.cumsum([0, *count])))
    own = np.empty((sum(count), group), np.int8)

    def differ(p):
        e, i = esc[p], first[p.start]
        q = _groups(qF[p], group)
        d = (q.astype(np.int16) - _groups(qB[p], group)).astype(np.int8)
        if e.any():
            mine = q[e]
            own[i:i + len(mine)] = mine
            d[e] = 0
        dq[p] = d.reshape(dq[p].shape)

    each(differ, parts)
    esc_idx = np.flatnonzero(esc.reshape(-1)).astype("<i4")
    flat = dq.reshape(-1)
    mask, n = np.empty((flat.size + 7) // 8, np.uint8), 0
    for p in spans(flat.size):                   # the changes move up to the front
        nz = flat[p] != 0
        mask[p.start // 8:(p.stop + 7) // 8] = np.packbits(nz)
        v = flat[p][nz]
        flat[n:n + v.size] = v
        n += v.size
    return _compress({
        "mask": (bytes_of(mask), "mask"),
        "vals": (bytes_of(flat[:n]), "vals"),
        "esc_idx": (bytes_of(esc_idx), "places"),
        "esc_scale": (bytes_of(smap.reshape(-1)[esc_idx].astype("<f2")), "scales"),
        "esc_codes": (pack_nibbles(own) if len(own) else b"", "codes")}, codec)


def _compress(streams: dict, codec: str) -> dict:
    """{name: (bytes, kind)} -> {name: compressed}, the longest first."""
    at("compressing", 0.95)
    todo = sorted(streams, key=lambda k: -len(streams[k][0]))
    done = dict(zip(todo, each(lambda k: z(streams[k][0], codec, streams[k][1]), todo)))
    return {k: done[k] for k in streams}


def grid_apply(qB: np.ndarray, sB: np.ndarray, streams: dict, group: int):
    out, inn = qB.shape
    n, ng = qB.size, sB.size
    mask = np.frombuffer(unz(streams["mask"], (n + 7) // 8), np.uint8)
    if 8 * mask.size < n:
        raise ValueError("mask too short")
    parts = spans(n)
    bits = lambda p: np.unpackbits(mask[p.start // 8:(p.stop + 7) // 8])[:p.stop - p.start]
    count = each(lambda p: int(np.count_nonzero(bits(p))), parts)
    first = dict(zip((p.start for p in parts), np.cumsum([0, *count])))
    vals = np.frombuffer(unz(streams["vals"], sum(count)), np.int8)
    if vals.size != sum(count):
        raise ValueError("value count does not match mask")
    if native.available():
        q = native.grid4_apply_raw(qB.reshape(-1), mask, vals)
    else:
        base, q = qB.reshape(-1), np.empty(n, np.int8)

        def add(p):
            nz, i = bits(p).view(bool), first[p.start]
            x = base[p].astype(np.int16)
            x[nz] += vals[i:i + np.count_nonzero(nz)]
            if x.min() < QMIN or x.max() > QMAX:
                raise ValueError("applied code out of range")
            q[p] = x

        each(add, parts)
    s = sB.copy()
    esc_idx = np.frombuffer(unz(streams["esc_idx"], 4 * ng), "<i4")
    if esc_idx.size:
        if esc_idx.min() < 0 or esc_idx.max() >= s.size:
            raise ValueError("escape index out of range")
        es = np.frombuffer(unz(streams["esc_scale"], 2 * ng), "<f2")
        ecb = unz(streams["esc_codes"], (esc_idx.size * group + 1) // 2)
        if es.size != esc_idx.size or len(ecb) != (esc_idx.size * group + 1) // 2:
            raise ValueError("escape stream size mismatch")
        q.reshape(-1, group)[esc_idx] = unpack_nibbles(ecb, (esc_idx.size, group))
        s.reshape(-1)[esc_idx] = es
    return q.reshape(out, inn), s


# ---------- q8g: 8-bit tensors (the output layer, v1.7) -----------------------
# int8 codes in -127..127 and one fp16 scale per group of Q8_GROUP along the input
# dim: s = amax/127, q = rint(w / s). Decode fp16(fp32(q)·fp32(s)), as q4g. A group
# of 32 with this rule is exactly GGML's Q8_0 block.

Q8_GROUP = 32
Q8MAX = 127


def quantize8(w32: np.ndarray):
    m, n = w32.shape
    at("rounding", 0.95)
    if isinstance(w32, np.ndarray) and w32.dtype == np.float32 and native.available():
        res = native.quantize_q8g(w32, Q8_GROUP)
        if res is not None:
            return res
    q, s = np.empty((m, n), np.int8), np.empty((m, n // Q8_GROUP), np.float16)

    def one(p):
        g = _groups(np.asarray(w32[p], np.float32), Q8_GROUP)
        t = (np.abs(g).max(axis=2) / np.float32(Q8MAX)).astype(np.float16)
        t[t == 0] = np.float16(1)
        s[p] = t
        q[p] = np.clip(np.rint(g / t.astype(np.float32)[..., None]), -Q8MAX, Q8MAX).reshape(
            q[p].shape)

    _work(one, w32.shape, Q8_GROUP, lambda c, p: c.quantize8(w32, q, s, Q8_GROUP, p))
    return q, s


def digest_q8g(shape, q: np.ndarray, s: np.ndarray) -> str:
    h = hashlib.sha256(b"q8g\0")
    h.update(repr((tuple(shape), Q8_GROUP)).encode())
    h.update(bytes_of(np.asarray(q, np.int8)))
    h.update(bytes_of(np.asarray(s, "<f2")))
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
    m, n = f32.shape
    esc, ratio = np.empty((m, n // G), bool), np.ones((m, n // G), np.float32)
    parts = pieces(f32.shape)

    def plan(p):
        g, s = _groups(f32[p], G), sB[p].astype(np.float32)
        own = np.abs(g).max(axis=2)
        base = np.abs(_groups(qB[p], G)).max(axis=2).astype(np.float32) * np.abs(s)
        # An all-zero group uses a placeholder scale of 1. Give it a real scale
        # as soon as the target needs nonzero weights.
        esc[p] = ((np.abs(np.rint(g / s[..., None])) > limit).any(axis=2)
                  | ((base == 0) & (own > 0)))
        np.divide(own, base, out=ratio[p], where=base > 0)

    at("comparing", 0.3)
    each(plan, parts)
    if np.median(ratio) < SHRUNK:
        esc |= ratio < np.float32(RESCALE)

    def diff(p, done=0):
        """done: values so far that aren't whole (shared_steps)."""
        g, s, gB = _groups(f32[p], G), sB[p].astype(np.float32)[..., None], \
            _groups(qB[p], G).astype(np.int16)
        if share:
            dq = g / s - gB
            dq[esc[p]] = 0
            dq, _ = shared_steps(dq / step, done)
            dq = np.clip(gB + (step * dq).astype(np.int16), -Q8MAX, Q8MAX) - gB
        else:
            dq = np.clip(np.rint(g / s), -Q8MAX, Q8MAX).astype(np.int16) - gB
            if step > 1:                           # coarser: fewer distinct differences to store
                dq = (step * np.rint(dq / step)).astype(np.int16)
                dq = np.clip(gB + dq, -Q8MAX, Q8MAX) - gB
        dq[esc[p]] = 0
        return dq.reshape(-1).astype("<i2")

    before = np.zeros(m, np.int64)                 # values in earlier rows that aren't whole
    if share:
        def count(p):
            y = _groups(f32[p], G) / sB[p].astype(np.float32)[..., None] - _groups(qB[p], G)
            y[esc[p]] = 0
            y /= step
            before[p] = np.count_nonzero(_not_whole(y, np.rint(y)), axis=(1, 2))

        each(count, parts)
        before = np.cumsum(before) - before

    def some(i, j):
        """Bytes i..j of all the differences, one row after the other."""
        i, j = i // 2, j // 2
        out = np.empty(j - i, "<i2")
        for p in pieces((-(-j // n) - i // n, n)):
            p = slice(p.start + i // n, p.stop + i // n)
            a, b = max(i, p.start * n), min(j, p.stop * n)
            out[a - i:b - i] = diff(p, int(before[p.start]))[a - p.start * n:b - p.start * n]
        return bytes_of(out)

    esc_idx = np.flatnonzero(esc.reshape(-1)).astype("<i4")
    eq, es = np.empty((esc_idx.size, G), np.int8), np.empty(esc_idx.size, "<f2")
    k = 0
    for p in parts:
        if esc[p].any():
            c, t = quantize8(_groups(f32[p], G)[esc[p]])
            eq[k:k + len(c)], es[k:k + len(c)] = c, t.reshape(-1)
            k += len(c)
    at("compressing", 0.9)
    return {"diff": z_parts(some, 2 * m * n, codec, "diff"), **_compress({
        "esc_idx": (bytes_of(esc_idx), "places"), "esc_scale": (bytes_of(es), "scales"),
        "esc_codes": (bytes_of(eq), "codes")}, codec)}


GRID8_KEYS = ("diff", "esc_idx", "esc_scale", "esc_codes")


def grid8_apply(qB: np.ndarray, sB: np.ndarray, streams: dict):
    G = Q8_GROUP
    n, ng = qB.size, sB.size
    base, q = qB.reshape(-1), np.empty(n, np.int8)

    def add(p, b):
        if len(b) != 2 * (p.stop - p.start):
            raise ValueError("diff stream size mismatch")
        x = base[p].astype(np.int32) + np.frombuffer(b, "<i2")
        if x.min() < -Q8MAX or x.max() > Q8MAX:
            raise ValueError("applied code out of range")
        q[p] = x

    diff = streams["diff"]
    if diff[:4] in (b"DP4R", b"DP4S") and native.available():
        raw_diff = np.frombuffer(unz(diff, 2 * n), "<i2")
        if raw_diff.size != n:
            raise ValueError("diff stream size mismatch")
        q = native.grid8_apply_diff(base, raw_diff)
    else:
        parts = blocks(diff)
        if parts and all(w[3] % 2 == w[4] % 2 == 0 for w in parts) and sum(w[4] for w in parts) == 2 * n:
            each(lambda w: add(slice(w[3] // 2, (w[3] + w[4]) // 2), _block(diff, w)), parts)
        else:
            diff = Stream(diff)
            for p in spans(n):
                add(p, diff.read(2 * (p.stop - p.start)))
            diff.end()
    q = q.reshape(-1, G)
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
