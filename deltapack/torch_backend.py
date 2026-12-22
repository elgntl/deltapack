"""Build a model's weights straight into PyTorch tensors on a device (GPU if there
is one), with no temporary folder on disk.

The numbers are the same as `get` writes: dequantization is fp16(fp32(q)·fp32(s)),
low-rank layers are added in fp32 with one rounding to fp16 (SPEC §3.1, §3.4),
then cast to the requested dtype. Integer work that is already cheap (unpacking
codes, applying grid4 deltas, sign1) stays in NumPy; the multiplies run on the
device.
"""
from __future__ import annotations

import numpy as np

from . import methods as M
from . import pack as P
from . import quant as Q
from . import st

_TORCH = {"F16": "float16", "BF16": "bfloat16", "F32": "float32", "F64": "float64",
          "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8",
          "BOOL": "bool"}


def _raw(torch, view, name, e, device):
    dt = e["dtype"]
    if dt == "BF16":     # NumPy has no bfloat16: move the bits, then reinterpret
        u = np.frombuffer(view.raw(name), "<u2").reshape(e["shape"]).copy()
        return torch.from_numpy(u.view(np.int16)).to(device).view(torch.bfloat16)
    arr = np.frombuffer(view.raw(name), st._NP[dt]).reshape(e["shape"]).copy()
    return torch.from_numpy(arr).to(device)


def _delta(torch, view, name, shape, device):
    """Σ of a tensor's unmerged layers, fp32, on the device (None if none)."""
    tot = None
    for kind, streams, meta in view.layers(name):
        if kind == "lowrank":
            m, n = shape
            r = int(meta["rank"])
            if len(streams["U"]) != 2 * m * r or len(streams["V"]) != 2 * r * n:
                raise ValueError(f"tensor {name}: lowrank stream size mismatch")
            u = torch.from_numpy(np.frombuffer(streams["U"], "<f2").reshape(m, r).copy())
            v = torch.from_numpy(np.frombuffer(streams["V"], "<f2").reshape(r, n).copy())
            d = u.to(device).float() @ v.to(device).float()
        else:
            d = torch.from_numpy(M.decode(kind, streams, shape, meta)).to(device)
        tot = d if tot is None else tot + d
    return tot


def tensor(view, name, device="cpu", dtype=None):
    """One tensor as torch: float weights in `dtype` (default: fp16 for 4-bit
    tensors, the stored dtype for raw ones); non-float raw tensors as stored."""
    import torch
    e = view.tensors[name]
    if e["kind"] == "raw":
        t = _raw(torch, view, name, e, device)
        if dtype is not None and e["dtype"] in st.FLOAT_DTYPES:
            t = t.to(dtype)
        return t
    m, k = Q.mat(e["shape"])
    if e["kind"] == "q8g":
        q, s = view.q8g(name)
        g = Q.Q8_GROUP
    else:
        q, s = view.q4g(name)
        g = view.group
    q = np.ascontiguousarray(q.reshape(m, k // g, g))
    qt = torch.from_numpy(q if q.flags.writeable else q.copy()).to(device)
    stt = torch.from_numpy(np.array(s, "<f2").reshape(m, k // g)).to(device)
    w = (qt.float() * stt.float()[..., None]).reshape(m, k).half()
    if e["kind"].startswith("q4g+"):
        d = _delta(torch, view, name, (m, k), device)
        w = (w.float() + d).half()
    w = w.reshape(e["shape"])
    return w if dtype is None else w.to(dtype)


def state_dict(view, device="cpu", dtype=None, progress=None) -> dict:
    """All tensors of `view` as {name: torch.Tensor} on `device`."""
    names = sorted(view.tensors)
    out = {}
    for i, n in enumerate(names):
        if progress:
            progress(i, len(names), n)
        if isinstance(view, P.Pack) and view.digest(n) != view.tensors[n]["sha256"]:
            raise P.IntegrityError(f"tensor {n}: hash mismatch")
        out[n] = tensor(view, n, device, dtype)
    return out
