"""Indexed updates for quantized tensors and additive sparse residuals."""
from __future__ import annotations

import math

import numpy as np

from . import quant as Q

INDEXED = ("append_rows", "replace_rows", "sparse_blocks")
RESIDUAL = ("sparse", "lowrank+sparse")


def indices(data, count, limit):
    """Strictly increasing absolute little-endian uint32 positions."""
    if not 0 <= count <= limit or len(data) != count * 4:
        raise ValueError("invalid sparse index count")
    pos = np.frombuffer(data, "<u4")
    if count and (pos[-1] >= limit or np.any(pos[1:] <= pos[:-1])):
        raise ValueError("sparse indices out of range or unordered")
    return pos


def residual(d, fraction=None):
    flat = d.ravel()
    if flat.size > 2**32:
        raise ValueError("sparse updates support up to 2^32 elements per tensor")
    if fraction is None:
        pos = np.flatnonzero(flat)
    else:
        k = min(flat.size, math.ceil(fraction * flat.size))
        if k == 0:
            pos = np.empty(0, dtype=np.int64)
        else:
            top = np.argpartition(np.abs(flat), flat.size - k)[-k:]
            pos = np.sort(top[flat[top] != 0])
    vals = flat[pos].astype("<f2")
    if not np.isfinite(vals).all():
        raise ValueError("sparse update overflows fp16")
    return {"idx": pos.astype("<u4").tobytes(), "val": vals.tobytes()}, {"nnz": int(pos.size)}


def residual_parts(streams, shape, meta):
    count = int(meta["nnz"])
    pos = indices(streams["idx"], count, math.prod(shape))
    if len(streams["val"]) != 2 * count:
        raise ValueError("sparse value count mismatch")
    vals = np.frombuffer(streams["val"], "<f2")
    if not np.isfinite(vals).all():
        raise ValueError("non-finite sparse values")
    return pos, vals


def encode(kind, q, s, bits, group, pos=None):
    """q and s are either new rows or the complete target arrays."""
    width = group if kind == "sparse_blocks" else q.shape[1]
    streams = {}
    if kind != "append_rows":
        if pos.size and pos[-1] >= 2**32:
            raise ValueError("too many rows or blocks")
        streams["idx"] = pos.astype("<u4").tobytes()
        q = q.reshape(-1, width)[pos]
        s = s.reshape(-1, width // group)[pos]
    streams["codes"] = Q.pack_nibbles(q) if bits == 4 else q.astype("i1", copy=False).tobytes()
    streams["scales"] = s.astype("<f2", copy=False).tobytes()
    return streams


def parts(tm, streams, group):
    kind, bits = tm["kind"], int(tm["bits"])
    if bits not in (4, 8) or kind not in INDEXED:
        raise ValueError("invalid indexed patch layout")
    rows, cols = Q.mat(tm["shape"])
    group = Q.Q8_GROUP if bits == 8 else group
    if group < 1 or cols < 1 or cols % group or rows < 1:
        raise ValueError("invalid indexed patch dimensions")
    width = group if kind == "sparse_blocks" else cols
    count = int(tm["count"])
    if count <= 0 or count > rows * (cols // width):
        raise ValueError("invalid number of rows or blocks")
    pos = None
    keys = {"codes", "scales"}
    if kind != "append_rows":
        keys.add("idx")
        pos = indices(streams["idx"], count, rows * (cols // width))
    if set(streams) != keys or len(streams["codes"]) != (count * width * bits + 7) // 8:
        raise ValueError("indexed patch stream size mismatch")
    shp = (count, width)
    if bits == 8:
        q, s = Q.unpack_q8(streams["codes"], streams["scales"], shp)
    else:
        q = Q.unpack_nibbles(streams["codes"], shp)
        s = np.frombuffer(streams["scales"], "<f2").reshape(count, width // group)
    if not np.isfinite(s).all():
        raise ValueError("non-finite indexed scales")
    return pos, q, s


def apply(parent, name, tm, streams):
    bits = int(tm["bits"])
    want = f"q{bits}g"
    pe = parent.tensors[name]
    if pe["kind"] != want or pe["shape"][1:] != tm["shape"][1:]:
        raise ValueError(f"{name}: indexed patch does not match the parent layout")
    pos, q, s = parts(tm, streams, parent.group)
    qb, sb = parent.q8g(name) if bits == 8 else parent.q4g(name)
    if pos is None:
        if len(qb) + len(q) != tm["shape"][0]:
            raise ValueError(f"{name}: invalid appended row count")
        return want, np.concatenate((qb, q)), np.concatenate((sb, s)), []
    if len(qb) != tm["shape"][0]:
        raise ValueError(f"{name}: replacement cannot resize the tensor")
    qo, so = qb.copy(), sb.copy()
    qo.reshape(-1, q.shape[1])[pos] = q
    so.reshape(-1, s.shape[1])[pos] = s
    return want, qo, so, []
