"""Build a model's weights straight into PyTorch tensors on a device (GPU if there
is one), with no temporary folder on disk.

The numbers are the same as `get` writes: dequantization is fp16(fp32(q)·fp32(s)),
low-rank layers are added in fp32 with one rounding to fp16 (SPEC §3.1, §3.4),
then cast to the requested dtype. Packed Q4 base codes, sign bits and sparse
updates can be expanded on device. Grid streams and chain verification stay
on the host.
"""
from __future__ import annotations

import numpy as np

from . import methods as M
from . import pack as P
from . import quant as Q
from . import patches as X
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


def _upload(torch, data, dtype, device):
    return torch.from_numpy(np.frombuffer(data, dtype).copy()).to(device)


def _unpack4(torch, codes, shape, device):
    """Transfer two codes per byte, then unpack low nibble first."""
    data = _upload(torch, codes, "u1", device)
    q = torch.stack((data & 15, data >> 4), dim=1).flatten()
    return (q[:shape[0] * shape[1]].to(torch.int8) - 8).reshape(shape)


def _layer(torch, kind, streams, shape, meta, device):
    m, n = shape
    if kind == "sign1":
        pos = M.sign1_indices(streams, shape, meta)
        data = _upload(torch, streams["signs"], "u1", device)
        shifts = torch.arange(7, -1, -1, device=device, dtype=torch.int32).to(torch.uint8)
        bits = ((data[:, None] >> shifts) & 1).flatten()[:m * n]
        scale = _upload(torch, streams["scale"], "<f2", device).float()
        d = (bits.float().mul_(2).sub_(1).view(m, n) * scale[:, None])
        d.view(-1)[torch.from_numpy(pos).to(device)] = _upload(torch, streams["oval"], "<f2", device).float()
        return d
    if kind in ("lowrank", "lowrank+sparse"):
        rank = M.validate_lowrank(streams, shape, meta)
        u = _upload(torch, streams["U"], "<f2", device).reshape(m, rank)
        v = _upload(torch, streams["V"], "<f2", device).reshape(rank, n)
        d = u.float() @ v.float()
    elif kind == "sparse":
        d = torch.zeros(shape, device=device, dtype=torch.float32)
    else:
        raise ValueError(f"unknown layer {kind}")
    if kind in X.RESIDUAL:
        pos, vals = X.residual_parts(streams, shape, meta)
        idx = torch.from_numpy(pos.astype(np.int64)).to(device)
        d.view(-1)[idx] += torch.from_numpy(vals.copy()).to(device).float()
    return d


def _packed4(view, name):
    """Get packed Q4 bytes through adapter-only chains without expanding codes on CPU.

    Grid and indexed changes use the canonical host-side resolver. For the fast
    path validate each link's digest and all payload hashes before device work.
    """
    if not view.tensors[name]["kind"].startswith("q4g"):
        return None
    if isinstance(view, P.Pack):
        f, layers = view.f, view.layers(name)
    elif isinstance(view, P.Applied):
        tm = view.dtensors[name]
        kind = tm["kind"]
        if kind == "q4g":
            f, layers = view.d, []
        elif kind == "same" or kind in M.UNMERGED:
            previous = _packed4(view.parent, name)
            if previous is None or kind == "same":
                return previous
            streams = {k: view.d.get_bytes(f"{name}::d::{k}") for k in tm["streams"]}
            if M.stream_hash(streams) != tm["payload_sha256"]:
                raise P.IntegrityError(f"tensor {name}: payload hash mismatch")
            digest = M.digest_unmerged(kind, view.parent.tensors[name]["sha256"],
                                       streams, tm["delta_meta"])
            if digest != tm["sha256_out"]:
                raise P.IntegrityError(f"tensor {name}: output hash mismatch")
            codes, scales, layers = previous
            return codes, scales, layers + [(kind, streams, tm["delta_meta"])]
        else:
            return None
    else:
        return None
    e = view.tensors[name]
    shape = e["shape"]
    codes, scales = f.get_bytes(f"{name}::codes"), f.get_bytes(f"{name}::scales")
    m, n = Q.mat(shape)
    if (view.group < 1 or n % view.group or len(codes) != (m * n + 1) // 2 or
            len(scales) != 2 * m * (n // view.group) or len(layers) > P.MAX_LAYERS):
        raise st.FormatError(f"tensor {name}: invalid packed Q4 layout")
    digest = Q.digest_packed_q4g(shape, codes, scales, view.group)
    if layers and digest != e["base_sha256"]:
        raise P.IntegrityError(f"tensor {name}: base part hash mismatch")
    if P.chain_digest(digest, layers) != e["sha256"]:
        raise P.IntegrityError(f"tensor {name}: hash mismatch")
    return codes, scales, layers


def _delta(torch, layers, shape, device):
    """Σ of a tensor's unmerged layers, fp32, on the device (None if none)."""
    tot = None
    for kind, streams, meta in layers:
        d = _layer(torch, kind, streams, shape, meta, device)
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
    packed = (_packed4(view, name) if e["kind"].startswith("q4g")
              and torch.device(device).type != "cpu" else None)
    if packed is not None:
        codes, scales, layers = packed
        g = view.group
        qt = _unpack4(torch, codes, (m, k), device)
        stt = _upload(torch, scales, "<f2", device)
    else:
        if e["kind"] == "q8g":
            q, s = view.q8g(name)
            g = Q.Q8_GROUP
        else:
            q, s = view.q4g(name)
            g = view.group
        q = np.ascontiguousarray(q)
        qt = torch.from_numpy(q if q.flags.writeable else q.copy()).to(device)
        stt = torch.from_numpy(np.array(s, "<f2")).to(device)
    qt = qt.reshape(m, k // g, g)
    stt = stt.reshape(m, k // g)
    w = (qt.float() * stt.float()[..., None]).reshape(m, k).half()
    if e["kind"].startswith("q4g+"):
        if packed is None:
            layers = view.layers(name)
        d = _delta(torch, layers, (m, k), device)
        w = (w.float() + d).half()
    w = w.reshape(e["shape"])
    return w if dtype is None else w.to(dtype)


def state_dict(view, device="cpu", dtype=None, progress=None) -> dict:
    """All tensors of `view` as {name: torch.Tensor} on `device`."""
    cpu = str(device).split(":")[0] == "cpu"

    def one(n, _):
        on_device = not cpu and view.tensors[n]["kind"].startswith("q4g")
        if isinstance(view, P.Pack) and not on_device and view.digest(n) != view.tensors[n]["sha256"]:
            raise P.IntegrityError(f"tensor {n}: hash mismatch")
        return tensor(view, n, device, dtype)

    return P.for_each(sorted(view.tensors), one, {}, progress, "Loading the weights",
                      P._sizes(view.tensors, tensors=view.tensors), cost=16, alone=not cpu)
