"""Delta methods (SPEC §3.4). Each turns one 2-D tensor update into streams.

grid4    fine-tune quantized on the base grid; result is a plain q4g tensor (patch mode)
lowrank  Δ ≈ U·V, fp16, rank chosen by energy (adapter mode, unmerged)
sign1    Δ ≈ α_row · sign(Δ), plus optional exact outliers (unmerged; ~1–1.3 bit/weight)
auto     per tensor (v1.3): lowrank when the energy target is reachable within
         max_rank (sign1 instead if that lowrank costs > LOWRANK_PREFERENCE × sign1);
         grid4 when it is not (the rank cap would drop much of the update).
         A pack with grid4 tensors serves in patch mode; for an all-adapter pack
         use --method lowrank. Without base codes (measure, encode()) the capped
         case falls back to lowrank at max_rank.

lowrank and sign1 encode the *true* update Δ = F − B, so they need the original
base weights at pack time (the base's own quantization error is never shipped, D3).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from . import quant as Q
from . import patches as X

METHODS = ("grid4", "lowrank", "sign1", "auto")
# Evidence (docs/eval-results.md, 3 real pairs): calibrated lowrank (+absorb)
# beat sign1 end-to-end on every pair at similar size, even where sign1 had the
# lower per-layer output error, and even when rank 64 holds little of the
# update's energy. Choosing sign1 per tensor by bytes or by layer error both
# cost quality. So auto takes lowrank unless it is this many times larger.
# v1.3 (docs/eval3-results.md, 7B and SD1.5): where the rank cap binds, the
# capped lowrank loses the fine-tune (SD1.5 merges: images revert toward the
# base) or costs 14x grid4's bytes for the same quality (7B SFT+DPO). So auto
# sends capped tensors to grid4, which is never far from plain 4-bit quality.
LOWRANK_PREFERENCE = 8.0
UNMERGED = ("lowrank", "sign1", *X.RESIDUAL)
ADVANCED = ("auto-v2", "full", *X.RESIDUAL, *X.INDEXED)
MEASURED = "auto-v3"                  # autov3.py: runs the fine-tune to see what matters in it
V4 = "auto-v4"                        # autov4.py: faster/smaller rANS + fused native apply
PACK_METHODS = (*METHODS, "auto-v2", MEASURED, V4, *ADVANCED[1:])


@dataclass
class Options:
    energy: float = 0.99      # lowrank: fraction of update energy to keep
    max_rank: int = 64        # lowrank: never above this
    outliers: float = 0.01    # sign1: fraction of weights stored exactly (0 → pure 1-bit)
    seed: int = 0             # randomized SVD (encoder only; decode never depends on it)
    absorb: bool = False      # lowrank: also fit the base's 4-bit error in the kept directions (LoftQ)
    codec: str = "lzma"       # stream compression: lzma (smaller) or zlib (faster)


# ------------------------------------------------------------------ lowrank

WHOLE = 1 << 27        # st.Rows of up to this many weights are read at once, as that is faster


def _whole(d):
    """An array, or st.Rows that are too many for one."""
    return np.asarray(d) if isinstance(d, np.ndarray) or d.size <= WHOLE else d


def _few(fn, shape):
    """fn(p) for large pieces of a matrix, at most 8 at a time: each takes about 100 MB."""
    parts = Q.pieces(shape, WHOLE // 16)
    for i in range(0, len(parts), 8):
        yield from Q.each(fn, parts[i:i + 8])


def _times(d, x: np.ndarray) -> np.ndarray:
    """d @ x"""
    if isinstance(d, np.ndarray):
        return d @ x
    out = np.empty((d.shape[0], x.shape[1]), np.float32)

    def one(p):
        out[p] = d[p] @ x

    for _ in _few(one, d.shape):
        pass
    return out


def _t_times(d, x: np.ndarray) -> np.ndarray:
    """d.T @ x"""
    if isinstance(d, np.ndarray):
        return d.T @ x
    return sum(_few(lambda p: d[p].T @ x[p], d.shape))


def _energy(d) -> float:
    return sum(Q.each(lambda p: float(np.sum(d[p].astype(np.float64) ** 2)), Q.pieces(d.shape)))


def top_singular(d: np.ndarray, k: int, seed: int = 0, power: int = 2, least: float = 0):
    """Randomized SVD: top-k (U, s, Vt) of d. Encoder-side only.
    least: returns None if the top k clearly hold less of d's energy than this. If they held 99% of it,
    the first sketch would catch over 90%, whatever the rest looks like (Halko et al. 2011,
    theorem 10.5); so if it catches less than half of `least`, there is no need to go on."""
    m, n = d.shape
    k = min(k, m, n)
    rng = np.random.default_rng(seed)
    y = _times(d, rng.standard_normal((n, min(k + 10, n))).astype(np.float32))
    for _ in range(power):
        y, _ = np.linalg.qr(y)
        y = _t_times(d, y)
        if least and np.sum(y.astype(np.float64) ** 2) < least / 2:
            return None
        y = _times(d, y)
    qm, _ = np.linalg.qr(y)
    b = qm.T @ d if isinstance(d, np.ndarray) else _t_times(d, qm).T
    u, s, vt = np.linalg.svd(b, full_matrices=False)
    return (qm @ u)[:, :k], s[:k], vt[:k]


def output_energy(d: np.ndarray, H: np.ndarray) -> float:
    """tr(d H dᵀ) = ‖d X‖² / N, via BLAS (an unoptimized einsum is O(m·n²) in C loops)."""
    return float(np.sum((d.astype(np.float32) @ H.astype(np.float32)).astype(np.float64)
                        * d.astype(np.float64)))


def lowrank_plan(d: np.ndarray, opt: Options, H=None, reach: bool = False):
    """Smallest rank reaching opt.energy (or None), and the SVD pieces.
    With H, energy and factors are measured in output space (‖ΔX‖).
    reach: (None, None) as soon as it is clear that no allowed rank reaches it."""
    d = _whole(d) if H is None else np.asarray(d)
    if H is None:
        total = _energy(d)
        if total <= 0:
            return 0, None
        found = top_singular(d, opt.max_rank, opt.seed, least=opt.energy * total if reach else 0)
        if found is None:
            return None, None
        (u, s, vt), L = found, None
    else:
        from .calib import whitened_svd
        u, s, vt, L = whitened_svd(d, H, opt.max_rank)
        total = output_energy(d, H)
        if total <= 0:
            return 0, None
    cum = np.cumsum(s.astype(np.float64) ** 2) / total
    hit = np.flatnonzero(cum >= opt.energy)
    r = int(hit[0]) + 1 if hit.size else None
    return r, (u, s, vt, cum, L)


def lowrank_encode(d, opt: Options, plan=None, H=None, d_fit=None):
    r, parts = plan if plan is not None else lowrank_plan(d, opt, H)
    if r is None:
        r = len(parts[1])  # energy target not reached: use max rank
    if r and d_fit is not None:  # LoftQ can have a zero residual even when d is nonzero.
        parts = lowrank_plan(d_fit, Options(max_rank=r, seed=opt.seed), H)[1]
        if parts is None:
            r = 0
    if r == 0:
        u = np.zeros((d.shape[0], 1), np.float16)
        v = np.zeros((1, d.shape[1]), np.float16)
    else:
        uu, s, vt, _, L = parts
        rs = np.sqrt(s[:r]).astype(np.float32)
        vrows = vt[:r] * rs[:, None]
        if L is not None:
            from .calib import unwhiten
            vrows = unwhiten(vrows, L)
        u = (uu[:, :r] * rs).astype(np.float16)
        v = vrows.astype(np.float16)
    return {"U": u.astype("<f2").tobytes(), "V": v.astype("<f2").tobytes()}, {"rank": int(u.shape[1])}


def validate_lowrank(streams, shape, meta) -> int:
    """Check factor sizes without allocating or computing the dense update."""
    m, n = shape
    r = int(meta["rank"])
    if r < 1 or len(streams["U"]) != 2 * m * r or len(streams["V"]) != 2 * r * n:
        raise ValueError("lowrank stream size mismatch")
    return r


def lowrank_decode(streams, shape, meta) -> np.ndarray:
    m, n = shape
    r = validate_lowrank(streams, shape, meta)
    u = np.frombuffer(streams["U"], "<f2").reshape(m, r).astype(np.float32)
    v = np.frombuffer(streams["V"], "<f2").reshape(r, n).astype(np.float32)
    return u @ v


# -------------------------------------------------------------------- sign1

def sign1_encode(d, opt: Options, H=None):
    d = np.asarray(d)
    m, n = d.shape
    flat = d.reshape(-1)
    k = int(round(opt.outliers * flat.size))
    if H is not None:
        from .calib import sign1_calibrated
        oidx, alpha = sign1_calibrated(d, H, opt.outliers)
    else:
        if k:
            oidx = np.sort(np.argpartition(np.abs(flat), flat.size - k)[flat.size - k:]).astype(np.int64)
        else:
            oidx = np.zeros(0, np.int64)
        a = np.abs(d)
        keep = np.ones(flat.size, bool)
        keep[oidx] = False
        keep = keep.reshape(m, n)
        cnt = keep.sum(axis=1)
        alpha = (np.where(keep, a, 0).sum(axis=1) / np.maximum(cnt, 1)).astype(np.float16)
    gaps = np.diff(oidx, prepend=0).astype("<u4")
    return {
        "signs": np.packbits(flat >= 0).tobytes(),
        "scale": alpha.astype("<f2").tobytes(),
        "oidx": Q.z(gaps.tobytes(), opt.codec),
        "oval": flat[oidx].astype("<f2").tobytes(),
    }, {"outliers": int(k)}


def sign1_indices(streams, shape, meta) -> np.ndarray:
    m, n = shape
    size = m * n
    k = int(meta["outliers"])
    if len(streams["signs"]) != (size + 7) // 8 or len(streams["scale"]) != 2 * m \
            or len(streams["oval"]) != 2 * k:
        raise ValueError("sign1 stream size mismatch")
    gaps = np.frombuffer(Q.unz(streams["oidx"], 4 * k), "<u4").astype(np.int64)
    if gaps.size != k:
        raise ValueError("sign1 outlier count mismatch")
    idx = np.cumsum(gaps)
    if k and (idx[-1] >= size or (k > 1 and np.any(gaps[1:] == 0))):
        raise ValueError("sign1 outlier index out of range")
    return idx


def sign1_decode(streams, shape, meta) -> np.ndarray:
    idx = sign1_indices(streams, shape, meta)
    m, n = shape
    size = m * n
    bits = np.unpackbits(np.frombuffer(streams["signs"], np.uint8))[:size]
    sgn = bits.astype(np.float32) * 2 - 1
    alpha = np.frombuffer(streams["scale"], "<f2").astype(np.float32)
    d = (sgn.reshape(m, n) * alpha[:, None]).reshape(-1)
    d[idx] = np.frombuffer(streams["oval"], "<f2").astype(np.float32)
    return d.reshape(m, n)


# ------------------------------------------------------------------ shared

def encode(method: str, d: np.ndarray, opt: Options, H=None, d_fit=None):
    """Encode update d (fp32 [m, n]) with an unmerged method. Returns (kind, streams, meta).
    H: layer input statistics XᵀX/N (calibrated encoding). d_fit: alternative
    lowrank fit target, used with opt.absorb (F − deq(base) instead of F − B)."""
    fit = d_fit if opt.absorb else None
    if method == "lowrank":
        s, meta = lowrank_encode(d, opt, H=H, d_fit=fit)
        return "lowrank", s, meta
    if method == "sign1":
        s, meta = sign1_encode(d, opt, H)
        return "sign1", s, meta
    if method == "auto":
        plan = lowrank_plan(d, opt, H)
        return encode_auto(d, opt, plan, H, d_fit)
    raise ValueError(f"unknown method {method}")


def auto_choice(d: np.ndarray, opt: Options, H=None):
    """(kind, plan): 'grid4' when the energy target is unreachable within max_rank."""
    plan = lowrank_plan(d, opt, H, reach=True)
    if plan[0] is None:
        return "grid4", plan
    return ("lowrank" if auto_prefers_lowrank(d.shape, plan[0], opt) else "sign1"), plan


def encode_auto(d, opt, plan, H=None, d_fit=None):
    """Unmerged part of auto: lowrank (capped at max_rank if need be) or sign1."""
    fit = d_fit if opt.absorb else None
    if auto_prefers_lowrank(d.shape, plan[0] or opt.max_rank, opt):
        s, meta = lowrank_encode(d, opt, plan, H=H, d_fit=fit)
        return "lowrank", s, meta
    s, meta = sign1_encode(d, opt, H)
    return "sign1", s, meta


def sign1_bytes(shape, opt: Options) -> float:
    m, n = shape
    return m * n / 8 + 2 * m + 3.5 * opt.outliers * m * n  # outlier ≈ fp16 + ~1.5 B gap


def auto_prefers_lowrank(shape, rank, opt: Options) -> bool:
    if rank is None:  # energy target not reachable: lowrank runs at max_rank
        rank = opt.max_rank
    m, n = shape
    return 2 * max(rank, 1) * (m + n) <= LOWRANK_PREFERENCE * sign1_bytes(shape, opt)


def decode(kind: str, streams, shape, meta) -> np.ndarray:
    if kind in X.RESIDUAL:
        pos, vals = X.residual_parts(streams, shape, meta)
        out = (lowrank_decode(streams, shape, meta) if kind == "lowrank+sparse"
               else np.zeros(shape, dtype=np.float32))
        out.reshape(-1)[pos] += vals.astype(np.float32)
        return out
    if kind == "lowrank":
        return lowrank_decode(streams, shape, meta)
    if kind == "sign1":
        return sign1_decode(streams, shape, meta)
    raise ValueError(f"unknown kind {kind}")


def materialize(q, s, group, delta: np.ndarray) -> np.ndarray:
    """deq(base) + Δ̂ in fp32, one rounding to fp16."""
    return (Q.dequant(q, s, group).astype(np.float32) + delta).astype(np.float16)


def stream_hash(streams: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(streams):
        h.update(k.encode() + b"\0" + hashlib.sha256(streams[k]).digest())
    return h.hexdigest()


def digest_unmerged(kind: str, base_digest: str, streams: dict, meta: dict) -> str:
    h = hashlib.sha256(b"q4g+" + kind.encode() + b"\0")
    h.update(base_digest.encode())
    h.update(repr(sorted(meta.items())).encode())
    h.update(stream_hash(streams).encode())
    return h.hexdigest()


def fidelity(d_true: np.ndarray, d_hat: np.ndarray) -> dict:
    a, b = d_true.astype(np.float64).ravel(), d_hat.astype(np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return {"cosine": float(a @ b / (na * nb)) if na and nb else (1.0 if na == nb else 0.0),
            "rel_err": float(np.linalg.norm(a - b) / na) if na else 0.0}
