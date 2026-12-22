"""q4g base quantization and grid4 shared-grid deltas (SPEC §3). Normative."""
from __future__ import annotations

import hashlib
import lzma
import zlib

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

RESCALE = 0.9    # in a shrunken tensor, escape groups whose own scale is below this × the base's
SHRUNK = 0.95    # a tensor has shrunk when its median own/base scale ratio is below this


def grid_plan(sB: np.ndarray, f32: np.ndarray, group: int, rescale: float | None = None):
    """Escape groups and the scale map the fine-tune is coded on: base scales,
    except escape groups, which get their own scale (rule of §3.1). A group escapes
    when it leaves the base grid's range, or (encoder choice, v1.6) when its own
    scale is finer than `rescale` × the base scale in a tensor whose weights shrank as a
    whole (median scale ratio below SHRUNK), e.g. a later training checkpoint."""
    rescale = RESCALE if rescale is None else rescale
    raw = codes_raw(f32, sB, group)
    esc = ((raw < QMIN) | (raw > QMAX)).any(axis=2)          # [out, ng]
    if rescale > 0:
        own = scales_for(f32, group).astype(np.float32)
        base = sB.astype(np.float32)
        if np.median(own / base) < SHRUNK:
            esc |= own < np.float32(rescale) * base
    smap = sB.copy()
    if esc.any():
        fg = _groups(f32, group)[esc]                        # [n_esc, group]
        smap[esc] = scales_for(fg, group).reshape(-1)
    return esc, smap


def grid_encode(qB: np.ndarray, sB: np.ndarray, f32: np.ndarray, group: int,
                qF: np.ndarray | None = None, plan=None, codec: str = "lzma") -> dict:
    """Return compressed streams for ΔQ = codes(F on base grid) − qB.
    qF/plan: codes chosen by a calibrated encoder on grid_plan's scale map
    (default: round to nearest)."""
    esc, smap = plan if plan is not None else grid_plan(sB, f32, group)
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


def z(b: bytes, codec: str = "lzma") -> bytes:
    """Compress one stream. Streams are self-identifying (zlib / xz magic)."""
    if codec == "zlib":
        return zlib.compress(b, 9)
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
