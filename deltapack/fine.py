"""Layers on a finer grid than the base pack's (auto-v3, SPEC §12).

The base pack has 4-bit codes q with one scale s per group. A finer layer has the codes
t·q + j on the scale s/t: the base already says roughly where each weight is, so j is small and
takes few bits. For every weight, j is the one with the least

    importance · error² + price · bits(j)

so a finer value is used where it pays. The importance comes from `matter`; the price of a bit is
the same in the whole model, which divides the bytes between and within all layers."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import native, quant as Q
from .streams import unz, z
from .work import at, each

KIND = "fine"
KEYS = ("codes", "far")
TIMES = (1, 2, 4, 8, 16)                # grids for a 4-bit parent: so many times finer
STEPS = (1, 2, 4, 8, 16, 32)            # for an 8-bit parent: so many of its steps at once
G = Q.Q8_GROUP

TOP = 60                                # rarer differences count as long as this one
SAMPLE = 1 << 17                        # weights on which a grid is chosen
SMOOTH, SMOOTH_WORDS = 0.3, 0.8         # part of the importance that all rows (columns) share
LINKS = 0.5                             # how far the measured links between inputs are trusted
ARRIVE = 1.0                            # part of the change that rounding would lose, to make up for
LOST = 4.0                              # how much worse a change that is lost is than rounding errors
REACH = 4.0                             # and at most this many times the change on top of it
COLUMNS, TOGETHER = 128, 16             # columns at a time in `_linked`, and chosen at once (speed)


def smooth(rows, cols, words: bool = False):
    """(rows, cols) with r·c = importance per squared error. It is measured on some texts, and
    others use other rows, above all of a word table: so a part of it is spread evenly."""
    total = max(float(rows.sum()), 1e-38)
    a, b = SMOOTH_WORDS if words else SMOOTH, SMOOTH
    r = ((1 - a) * rows + a * rows.mean()) / total
    c = (1 - b) * cols + b * cols.mean()
    return r.astype(np.float32), c.astype(np.float32)


def _bits(hist) -> np.ndarray:
    """How many bits each difference takes, -TOP..TOP."""
    h = hist + 0.1
    return -np.log2(h / h.sum()).astype(np.float32)


def _count(j) -> np.ndarray:
    h = native.fine_count(j, TOP)
    if h is not None:
        return h
    return np.bincount(np.clip(j.ravel(), -TOP, TOP).astype(np.int64) + TOP, minlength=2 * TOP + 1)


def _best(y, m, bits, price):
    """Least m·(y − j)² + price·bits(j), for j one of the two whole numbers around y, or 0."""
    out = native.fine_best(y, m, bits, price, TOP)
    if out is not None:
        return out
    best = np.floor(y)
    cost = price * bits[np.clip(best, -TOP, TOP).astype(np.int32) + TOP] + m * np.square(y - best)
    j = best + 1
    c = price * bits[np.clip(j, -TOP, TOP).astype(np.int32) + TOP] + m * np.square(y - j)
    np.copyto(best, j, where=c < cost)
    np.minimum(cost, c, out=cost)
    np.copyto(best, 0, where=m * np.square(y) + price * bits[TOP] < cost)
    return best


@dataclass
class Choice:
    """How a layer is stored at a price, and what to expect of that."""
    grid: int                           # one of TIMES, or of STEPS
    bits: np.ndarray                    # of each difference
    push: float                         # see Layer.choose
    size: float                         # bytes
    kl: float


class Layer:
    """A layer w of a fine-tune, against its parent's codes q and scales s.

    8-bit parents (eight) already have fine steps, there several are taken at once."""

    def __init__(self, w, q, s, group: int, eight: bool = False):
        if group % G or q.shape[1] % G:
            raise ValueError(f"a finer grid needs groups of {G}, not {group}")
        self.shape, self.eight = q.shape, eight
        self.w, self.q = w, q
        self.s = s if group == G else np.repeat(s, group // G, axis=1)
        m, n = self.shape
        self.some = np.unique(np.linspace(0, m - 1, max(1, min(m, SAMPLE // n))).astype(np.int64))
        self.near = self._read(self.some)
        self.r = self.c = None
        self.known = {}

    def matters(self, rows, cols, words: bool = False):
        self.r, self.c = smooth(rows, cols, words)
        self.known = {}

    def forget(self):
        """Keep only what `choose` needs."""
        self.w = self.q = self.s = None

    def _read(self, p):
        def rows(a):
            if isinstance(p, slice) or isinstance(a, np.ndarray):
                return a[p]
            return np.concatenate([a[int(i):int(i) + 1] for i in p])

        w, q = rows(self.w), rows(self.q)
        if not np.isfinite(w).all():
            raise ValueError("non-finite source weights")
        s = rows(self.s)
        return w, q, s

    def _wanted(self, part, r, grid):
        """In steps of the grid: the differences, and the least and the most that keep the code
        within ±127 (finer steps reach less far). Then what an error of a step costs, and the
        step."""
        (w, q, s), (t, k) = part, (1, grid) if self.eight else (grid, 1)
        s = np.repeat((s.astype(np.float32) / np.float32(t)).astype(np.float16), G, axis=1)
        s = s.astype(np.float32)
        ok = s != 0                     # a scale too small for its type: these stay as they are
        y = np.divide(w, s, out=np.zeros_like(w), where=ok)
        old = t * q.astype(np.float32)
        y = (y - old) / np.float32(k)
        reach = (-Q.Q8MAX - old) / np.float32(k), (Q.Q8MAX - old) / np.float32(k)
        if not ok.all():
            y[~ok] = 0
        s *= np.float32(k)
        return y, reach, r[:, None] * np.square(s) * self.c, s

    def choose(self, price: float) -> Choice:
        """The best grid at this price, from some of the rows.

        Differences of 0 are the cheapest, and they keep the parent's value. So a part of every
        change would get lost, always in the same direction: rounding errors cancel out for the
        most part, this doesn't. The codes therefore aim past the target, by `push` times the
        change, such that all of it arrives on average."""
        if price in self.known:
            return self.known[price]
        best, cost, up = None, math.inf, self.shape[0] / len(self.some)
        for grid in STEPS if self.eight else TIMES:
            y, reach, m, _ = self._wanted(self.near, self.r[self.some], grid)
            if best is None:                            # to change nothing is the least one can do
                cost = LOST * float((m * np.square(y)).sum())
                best = Choice(grid, _bits(_count(np.zeros(y.size))), 0.0, 0.0, up * cost)
            bits, push, first = _bits(_count(np.rint(y))), 0.0, 0.0
            whole = float((m * np.square(y)).sum())
            for i in range(7 if whole else 3):
                j = _best(np.clip(y * np.float32(1 + push), *reach), m, bits, price)
                h = _count(j)
                bits = _bits(h)
                if whole and i < 6:
                    lost = -float((m * (j - y) * y).sum()) / whole
                    first = first if i else lost
                    push = min(max(push + lost - (1 - ARRIVE) * first, 0.0), REACH)
            size, kl = float((h * bits).sum()), float((m * np.square(y - j)).sum())
            if kl + price * size < cost:
                best, cost = Choice(grid, bits, push, up * size / 8, up * kl), kl + price * size
        self.known[price] = best
        return best

    def worth(self, some, error) -> float:
        """The KL of an error in the rows `some`, for the whole layer."""
        return float((self.r[some, None] * np.square(error) * self.c).sum()) * len(self.r) / len(some)

    def encode(self, price: float, choice: Choice | None = None, links=None):
        """-> (differences int16, expected KL). links: how the inputs of the layer go together
        (matter.Matter.inputs), weighted by how much they matter."""
        choice = choice or self.choose(price)
        M = None if links is None else self._root(links)
        out = np.empty(self.shape, np.int16)

        def one(p):
            y, reach, m, s = self._wanted(self._read(p), self.r[p], choice.grid)
            aim = y * np.float32(1 + choice.push)
            if M is None:
                j = _best(np.clip(aim, *reach), m, choice.bits, price)
                kl = float((m * np.square(y - j)).sum())
            else:
                j, kl = self._linked(y, aim, reach, np.copysign(np.sqrt(m), s), M, choice.bits, price)
            out[p] = j
            return kl

        at("choosing codes", 0.5)
        return out, sum(each(one, Q.pieces(self.shape)))

    def _root(self, links):
        """A = M·Mᵀ with M upper triangular, for A: how the columns' errors add up, 1 for each
        on its own. None if there is nothing to gain or it can't be done."""
        d = np.sqrt(np.maximum(np.diag(links), 1e-30))
        A = links / d[:, None] / d
        A *= np.float32(LINKS)
        A[np.diag_indices(len(A))] = 1
        try:
            return np.linalg.cholesky(A[::-1, ::-1].astype(np.float64))[::-1, ::-1].astype(np.float32)
        except np.linalg.LinAlgError:
            return None

    def _linked(self, y, aim, reach, step, M, bits, price):
        """Some rows, one block of columns after the other. A layer adds up its columns, so what
        rounding one of them did to the output can be taken back in later ones, as far as their
        inputs go together. The cost of the errors E is |E·M|², and column k of E·M has only the
        columns up to k in it: R is what the earlier ones made of it so far."""
        n, m = self.shape[1], len(y)
        y, aim, low, high, step = (np.ascontiguousarray(x.T) for x in (y, aim, *reach, step))
        J, R, f, total = np.empty((n, m), np.float32), np.zeros((n, m), np.float32), \
            np.diag(M)[:, None], 0.0
        for a in range(0, n, COLUMNS):
            b = min(a + COLUMNS, n)
            E = np.empty((b - a, m), np.float32)
            for i in range(a, b, TOGETHER):
                p = slice(i, min(i + TOGETHER, b))
                size = f[p] * step[p]
                want = aim[p] - np.divide(R[p], size, out=np.zeros_like(size), where=size != 0)
                np.clip(want, low[p], high[p], out=want)
                J[p] = _best(want, np.square(size), bits, price)
                e = E[i - a:p.stop - a] = (J[p] - y[p]) * step[p]
                total += float(np.square(R[p] + M[p, p].T @ e).sum())
                if p.stop < b:
                    R[p.stop:b] += M[p, p.stop:b].T @ e
            if b < n:
                R[b:] += M[a:b, b:].T @ E
        return J.T, total


def exact(w, q, s, group: int, grid: int):
    """-> (differences, grid): w on a 4-bit parent, each weight on the nearest step. The grid is
    `grid`, or a coarser one if that gives less error: finer ones don't reach as far."""
    ones, best = np.ones(len(w), np.float32), (math.inf, None, 1)
    l = Layer(w, q, s, group)
    l.c = np.ones(w.shape[1], np.float32)
    for t in reversed([t for t in TIMES if t <= grid]):
        out = np.empty(q.shape, np.int16)

        def one(p):
            y, reach, m, _ = l._wanted(l._read(p), ones[p], t)
            j = out[p] = np.rint(np.clip(y, *reach))
            return float((m * np.square(y - j)).sum())

        error = sum(each(one, Q.pieces(q.shape)))
        if error >= best[0]:
            break
        best = error, out, t
    return best[1:]


# --------------------------------------------------------------- streams

def _entropy_bits(syms: np.ndarray) -> float:
    """Estimated total bits for rANS-coding a symbol sample (entropy + 3-byte table/sym)."""
    _, counts = np.unique(syms, return_counts=True)
    p = counts / syms.size
    return float(-syms.size * np.sum(p * np.log2(p))) + 24.0 * counts.size


def _choose_wide(f: np.ndarray) -> bool:
    """Entropy-aware wide vs narrow decision for v4 rANS symbol streams.

    Because codec='v4' encodes logical symbols directly with 4-way rANS (unused
    symbols cost 0 bits), wide mode (-127..127, escape at ±128) only pays ~3 bytes
    per extra active symbol while eliminating 16-bit escapes for residuals in
    [-127..-8] U [8..127]. Pick wide whenever estimated total bits are smaller.
    """
    n = f.size
    if n == 0:
        return False
    step = max(1, n // 65536)
    sample = f[::step].astype(np.int32)
    scale = n / sample.size
    abs_s = np.abs(sample)

    # Narrow symbols: -7..7 (mod 16), 8 = escape (|v| > 7)
    n_far_mask = abs_s > 7
    n_syms = np.where(n_far_mask, 8, sample & 0x0F).astype(np.uint8)
    n_far_bits = 16.0 * int(np.count_nonzero(n_far_mask)) * scale
    narrow_bits = _entropy_bits(n_syms) * scale + n_far_bits

    # Wide symbols: -127..127 (int8->uint8), 128 = escape (|v| > 127)
    w_far_mask = abs_s > 127
    w_syms = np.where(w_far_mask, 128, sample.astype(np.int8).view(np.uint8)).astype(np.uint8)
    w_far_bits = 16.0 * int(np.count_nonzero(w_far_mask)) * scale
    wide_bits = _entropy_bits(w_syms) * scale + w_far_bits

    return wide_bits < narrow_bits


def pack(j, codec: str = "lzma") -> tuple[dict, dict]:
    """-> (streams, meta). For codec='v4', encodes differences directly as logical symbols
    with 4-way interleaved rANS (smaller and much faster to decode). Otherwise packs two
    differences in a byte if small, else one; the rare ones beyond that apart."""
    f, parts = j.reshape(-1), Q.spans(j.size)

    if codec == "v4" and native.available():
        wide = _choose_wide(f)
        at("compressing", 0.9)
        codes_b, far_b = native.fine_encode_v4_symbols(f, wide)
        return {"codes": codes_b, "far": far_b}, {"wide": wide, "sym_v4": True}

    def count(p):
        return np.count_nonzero(np.abs(f[p].astype(np.int32)) > 7)

    wide = bool(sum(each(count, parts)) > f.size // 200)
    limit = 127 if wide else 7
    out = np.empty(f.size if wide else (f.size + 1) // 2, np.uint8)

    def one(p):
        far = np.abs(f[p].astype(np.int32)) > limit
        x = np.where(far, -limit - 1, f[p]).astype(np.int8)
        if wide:
            out[p] = x.view(np.uint8)
        else:
            if x.size % 2:
                x = np.append(x, np.int8(0))
            x = x.view(np.uint8) & 15
            out[p.start // 2:(p.stop + 1) // 2] = x[::2] | x[1::2] << 4
        return f[p][far]

    far = np.concatenate(each(one, parts) or [np.empty(0, np.int16)]).astype("<i2")
    at("compressing", 0.9)
    return ({"codes": z(out.tobytes(), codec, "codes"), "far": z(far.tobytes(), codec, "diff")},
            {"wide": wide})


def unpack(streams: dict, wide: bool, shape) -> np.ndarray:
    n = math.prod(shape)
    size, limit = (n, 127) if wide else ((n + 1) // 2, 7)
    b = np.frombuffer(unz(streams["codes"], size), np.uint8)
    if b.size != size:
        raise ValueError("wrong number of differences")
    out, parts = np.empty(n, np.int16), Q.spans(n)

    def one(p):
        if wide:
            out[p] = b[p].view(np.int8)
        else:
            x = b[p.start // 2:(p.stop + 1) // 2]
            y = np.empty(2 * x.size, np.int16)
            y[::2], y[1::2] = x & 15, x >> 4
            y -= (y > 7) * np.int16(16)
            out[p] = y[:p.stop - p.start]
        return np.count_nonzero(out[p] == -limit - 1)

    count = each(one, parts)
    far = np.frombuffer(unz(streams["far"], 2 * sum(count)), "<i2")
    if far.size != sum(count):
        raise ValueError("wrong number of large differences")
    first = np.cumsum([0, *count])

    def put(i):
        x = out[parts[i]]
        x[x == -limit - 1] = far[first[i]:first[i + 1]]

    each(put, [i for i, c in enumerate(count) if c])
    return out.reshape(shape)


def apply(q, s, group: int, eight: bool, j, grid: int):
    """The finer layer: its 8-bit codes, and scales for groups of 32. Codes beyond ±127 are ±127."""
    if grid not in (STEPS if eight else TIMES):
        raise ValueError(f"unknown grid {grid}")
    if group % G or q.shape[1] % G:
        raise ValueError(f"a finer grid needs groups of {G}, not {group}")
    t, k = (1, grid) if eight else (grid, 1)
    out = np.empty(q.shape, np.int8)

    def one(p):
        x = t * q[p].astype(np.int32) + k * j[p].astype(np.int32)
        out[p] = np.clip(x, -Q.Q8MAX, Q.Q8MAX)

    each(one, Q.pieces(q.shape))
    s = s if group == G else np.repeat(s, group // G, axis=1)
    return out, (s.astype(np.float32) / np.float32(t)).astype("<f2")


def decode(q, s, group: int, eight: bool, tm: dict, streams: dict):
    """(codes, scales) of a stored layer, from its parent's. group: of the parent's 4-bit codes.
    Uses single-pass fused C++ apply when available (zero intermediate j allocation)."""
    grid = int(tm["grid"])
    wide = bool(tm["wide"])
    grp = G if eight else group
    if native.available():
        if grid not in (STEPS if eight else TIMES):
            raise ValueError(f"unknown grid {grid}")
        if grp % G or q.shape[1] % G:
            raise ValueError(f"a finer grid needs groups of {G}, not {grp}")
        t, k = (1, grid) if eight else (grid, 1)
        n = math.prod(q.shape)
        far = np.frombuffer(unz(streams["far"], 2 * n), "<i2")
        if tm.get("sym_v4"):
            out = native.fine_apply_v4_sym_rans_fused(q, t, k, streams["codes"], wide, far)
        elif streams["codes"][:4] == b"DP4R":
            out = native.fine_apply_rans_fused(q, t, k, streams["codes"], wide, far)
        else:
            size = n if wide else (n + 1) // 2
            raw_codes = unz(streams["codes"], size)
            out = native.fine_apply_fused(q, t, k, raw_codes, wide, far)
        if out is not None:
            sc = s if grp == G else np.repeat(s, grp // G, axis=1)
            return out, (sc.astype(np.float32) / np.float32(t)).astype("<f2")
    j = unpack(streams, wide, q.shape)
    return apply(q, s, grp, eight, j, grid)
