"""q4g base quantization and grid4 shared-grid deltas (SPEC §3). Normative."""
from __future__ import annotations

import hashlib
import zlib

import numpy as np

QMIN, QMAX = -8, 7


def eligible(shape, dtype: str, group: int) -> bool:
    return dtype in ("F32", "F16", "BF16") and len(shape) == 2 and shape[1] % group == 0 and shape[1] > 0


def _groups(w: np.ndarray, group: int) -> np.ndarray:
    out, inn = w.shape
    return w.reshape(out, inn // group, group)


def scales_for(w32: np.ndarray, group: int) -> np.ndarray:
    amax = np.abs(_groups(w32, group)).max(axis=2)
    s = (amax / np.float32(7)).astype(np.float16)
    s[s == 0] = np.float16(1)
    return s  # [out, in/group] fp16


def codes_raw(w32: np.ndarray, s: np.ndarray, group: int) -> np.ndarray:
    g = _groups(w32, group)
    return np.rint(g / s.astype(np.float32)[..., None])  # fp32, unclipped


def quantize(w32: np.ndarray, group: int):
    s = scales_for(w32, group)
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
    h = hashlib.sha256(b"q4g\0")
    h.update(repr((tuple(shape), group)).encode())
    h.update(pack_nibbles(q))
    h.update(np.ascontiguousarray(s, dtype="<f2").tobytes())
    return h.hexdigest()


def digest_raw(dtype: str, shape, data: bytes) -> str:
    h = hashlib.sha256(b"raw\0")
    h.update(repr((dtype, tuple(shape))).encode())
    h.update(data)
    return h.hexdigest()


# ---------- grid4: fine-tune quantized on the base's grid -------------------

def grid_encode(qB: np.ndarray, sB: np.ndarray, f32: np.ndarray, group: int) -> dict:
    """Return compressed streams for ΔQ = codes(F on base grid) − qB."""
    out, inn = f32.shape
    raw = codes_raw(f32, sB, group)                          # [out, ng, group]
    esc = ((raw < QMIN) | (raw > QMAX)).any(axis=2)          # [out, ng]
    qF = np.clip(raw, QMIN, QMAX).astype(np.int16)
    dq = (qF - _groups(qB, group).astype(np.int16)).astype(np.int8)
    dq[esc] = 0
    flat = dq.reshape(-1)
    nz = flat != 0
    esc_idx = np.flatnonzero(esc.reshape(-1)).astype("<i4")
    if esc_idx.size:
        fg = _groups(f32, group).reshape(-1, group)[esc_idx]
        s2 = scales_for(fg, group)                           # [n_esc, 1]
        q2 = np.clip(codes_raw(fg, s2, group), QMIN, QMAX).astype(np.int8)
        esc_s, esc_q = s2.reshape(-1).astype("<f2"), pack_nibbles(q2)
    else:
        esc_s, esc_q = np.zeros(0, "<f2"), b""
    z = lambda b: zlib.compress(b, 9)
    return {
        "mask": z(np.packbits(nz).tobytes()),
        "vals": z(flat[nz].tobytes()),
        "esc_idx": z(esc_idx.tobytes()),
        "esc_scale": z(esc_s.tobytes()),
        "esc_codes": z(esc_q),
    }


def unz(b: bytes, limit: int) -> bytes:
    """zlib decompress with an output cap (guards against zip bombs)."""
    d = zlib.decompressobj()
    out = d.decompress(b, limit + 1)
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
