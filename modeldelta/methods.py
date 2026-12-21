"""Delta methods (SPEC §3.4). Each turns one 2-D tensor update into streams.

grid4    fine-tune quantized on the base grid; result is a plain q4g tensor (patch mode)
lowrank  Δ ≈ U·V, fp16, rank chosen by energy (adapter mode, unmerged)
sign1    Δ ≈ α_row · sign(Δ), plus optional exact outliers (unmerged; ~1–1.3 bit/weight)
auto     per tensor: encode both lowrank and sign1, measure each one's error
         (output error ‖(Δ − Δ̂)X‖ with calibration, weight error without),
         keep the more accurate one unless it costs > LOWRANK_PREFERENCE × the other

lowrank and sign1 encode the *true* update Δ = F − B, so they need the original
base weights at pack time (the base's own quantization error is never shipped, D3).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from . import quant as Q

METHODS = ("grid4", "lowrank", "sign1", "auto")
# lowrank that reaches its energy target keeps ~all of the update; sign1 keeps
# ~80%. Eval (docs/eval) showed choosing sign1 to save bytes on small tensors
# costs real quality, so auto accepts lowrank up to this many times sign1's size.
LOWRANK_PREFERENCE = 2.0
UNMERGED = ("lowrank", "sign1")


@dataclass
class Options:
    energy: float = 0.99      # lowrank: fraction of update energy to keep
    max_rank: int = 64        # lowrank: never above this
    outliers: float = 0.01    # sign1: fraction of weights stored exactly (0 → pure 1-bit)
    seed: int = 0             # randomized SVD (encoder only; decode never depends on it)
    absorb: bool = False      # lowrank: also fit the base's 4-bit error in the kept directions (LoftQ)
    codec: str = "lzma"       # stream compression: lzma (smaller) or zlib (faster)


# ------------------------------------------------------------------ lowrank

def top_singular(d: np.ndarray, k: int, seed: int = 0, power: int = 2):
    """Randomized SVD: top-k (U, s, Vt) of d. Encoder-side only."""
    m, n = d.shape
    k = min(k, m, n)
    rng = np.random.default_rng(seed)
    y = d @ rng.standard_normal((n, min(k + 10, n))).astype(np.float32)
    for _ in range(power):
        y, _ = np.linalg.qr(y)
        y = d @ (d.T @ y)
    qm, _ = np.linalg.qr(y)
    u, s, vt = np.linalg.svd(qm.T @ d, full_matrices=False)
    return (qm @ u)[:, :k], s[:k], vt[:k]


def output_energy(d: np.ndarray, H: np.ndarray) -> float:
    """tr(d H dᵀ) = ‖d X‖² / N, via BLAS (an unoptimized einsum is O(m·n²) in C loops)."""
    return float(np.sum((d.astype(np.float32) @ H.astype(np.float32)).astype(np.float64)
                        * d.astype(np.float64)))


def lowrank_plan(d: np.ndarray, opt: Options, H=None):
    """Smallest rank reaching opt.energy (or None), and the SVD pieces.
    With H, energy and factors are measured in output space (‖ΔX‖)."""
    total_src = d if H is None else None
    if H is None:
        u, s, vt = top_singular(d, opt.max_rank, opt.seed)
        L = None
    else:
        from .calib import whitened_svd
        u, s, vt, L = whitened_svd(d, H, opt.max_rank)
    total = (float(np.sum(d.astype(np.float64) ** 2)) if total_src is not None
             else output_energy(d, H))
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
    if r == 0:
        u = np.zeros((d.shape[0], 1), np.float16)
        v = np.zeros((1, d.shape[1]), np.float16)
    else:
        if d_fit is not None:  # same rank, fitted to another target (LoftQ absorb)
            parts = lowrank_plan(d_fit, Options(max_rank=r, seed=opt.seed), H)[1]
        uu, s, vt, _, L = parts
        rs = np.sqrt(s[:r]).astype(np.float32)
        vrows = vt[:r] * rs[:, None]
        if L is not None:
            from .calib import unwhiten
            vrows = unwhiten(vrows, L)
        u = (uu[:, :r] * rs).astype(np.float16)
        v = vrows.astype(np.float16)
    return {"U": u.astype("<f2").tobytes(), "V": v.astype("<f2").tobytes()}, {"rank": int(u.shape[1])}


def lowrank_decode(streams, shape, meta) -> np.ndarray:
    m, n = shape
    r = int(meta["rank"])
    if len(streams["U"]) != 2 * m * r or len(streams["V"]) != 2 * r * n:
        raise ValueError("lowrank stream size mismatch")
    u = np.frombuffer(streams["U"], "<f2").reshape(m, r).astype(np.float32)
    v = np.frombuffer(streams["V"], "<f2").reshape(r, n).astype(np.float32)
    return u @ v


# -------------------------------------------------------------------- sign1

def sign1_encode(d, opt: Options, H=None):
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


def sign1_decode(streams, shape, meta) -> np.ndarray:
    m, n = shape
    size = m * n
    k = int(meta["outliers"])
    if len(streams["signs"]) != (size + 7) // 8 or len(streams["scale"]) != 2 * m \
            or len(streams["oval"]) != 2 * k:
        raise ValueError("sign1 stream size mismatch")
    bits = np.unpackbits(np.frombuffer(streams["signs"], np.uint8))[:size]
    sgn = bits.astype(np.float32) * 2 - 1
    alpha = np.frombuffer(streams["scale"], "<f2").astype(np.float32)
    d = (sgn.reshape(m, n) * alpha[:, None]).reshape(-1)
    gaps = np.frombuffer(Q.unz(streams["oidx"], 4 * k), "<u4").astype(np.int64)
    if gaps.size != k:
        raise ValueError("sign1 outlier count mismatch")
    idx = np.cumsum(gaps)
    if k and (idx[-1] >= size or (k > 1 and np.any(gaps[1:] == 0))):
        raise ValueError("sign1 outlier index out of range")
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
        return auto_encode(d, opt, H, fit)
    raise ValueError(f"unknown method {method}")


def _err(d, d_hat, H) -> float:
    r = (d - d_hat).astype(np.float32)
    return output_energy(r, H) if H is not None else float(np.sum(r.astype(np.float64) ** 2))


def auto_encode(d, opt: Options, H=None, fit=None):
    """Measured choice between lowrank and sign1 for one tensor (SPEC §3.4)."""
    plan = lowrank_plan(d, opt, H)
    lr_s, lr_m = lowrank_encode(d, opt, plan, H=H, d_fit=fit)
    sg_s, sg_m = sign1_encode(d, opt, H)
    # the error that matters is the delivered model's: deq(B) + Δ̂ − F, i.e. Δ̂ − (F − deq(B))
    # when that target is known (absorb), else Δ̂ − (F − B)
    target = fit if fit is not None else d
    cand = []
    for kind, s_, m_ in (("lowrank", lr_s, lr_m), ("sign1", sg_s, sg_m)):
        cand.append((kind, s_, m_, _err(target, decode(kind, s_, d.shape, m_), H),
                     sum(len(v) for v in s_.values())))
    best = min(cand, key=lambda c: c[3])
    other = cand[1] if best is cand[0] else cand[0]
    pick = best if best[4] <= LOWRANK_PREFERENCE * other[4] else other
    return pick[0], pick[1], pick[2]


def sign1_bytes(shape, opt: Options) -> float:
    m, n = shape
    return m * n / 8 + 2 * m + 3.5 * opt.outliers * m * n  # outlier ≈ fp16 + ~1.5 B gap


def auto_prefers_lowrank(shape, rank, opt: Options) -> bool:
    if rank is None:  # energy target not reachable within max_rank
        return False
    m, n = shape
    return 2 * max(rank, 1) * (m + n) <= LOWRANK_PREFERENCE * sign1_bytes(shape, opt)


def decode(kind: str, streams, shape, meta) -> np.ndarray:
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
