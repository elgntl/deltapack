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


def _raw(torch, arr, e, device):
    if e["dtype"] == "BF16":     # NumPy has no bfloat16: move the bits, then reinterpret
        return torch.from_numpy(arr.view(np.int16)).to(device).view(torch.bfloat16)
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


def _read(view, name, cpu: bool):
    """What _build needs of a tensor, checked: an array for a raw one, else (codes, scales,
    layers), with the codes packed as stored (bytes) if the device can unpack them."""
    e = view.tensors[name]
    if e["kind"] == "raw":
        dt = "<u2" if e["dtype"] == "BF16" else st._NP[e["dtype"]]
        return np.frombuffer(view.raw(name), dt).reshape(e["shape"]).copy()
    if e["kind"].startswith("q4g") and not cpu:
        packed = _packed4(view, name)
        if packed is not None:
            return packed
    q, s = view.q8g(name) if e["kind"] == "q8g" else view.q4g(name)
    q = np.ascontiguousarray(q)
    return (q if q.flags.writeable else q.copy(), np.array(s, "<f2"),
            view.layers(name) if e["kind"].startswith("q4g+") else [])


def _single(torch):
    """PyTorch must not split the math of this thread any further (see state_dict)."""
    if torch.get_num_threads() > 1:                  # each thread has a setting of its own
        torch.set_num_threads(1)


def _dequantize(torch, codes, scales, shape, group, dtype):
    """On the CPU, on several cores. The same numbers as the lines at the end of _build."""
    m, k = shape
    codes, scales = codes.reshape(m, k), scales.reshape(m, k // group)
    out = torch.empty((m, k), dtype=dtype or torch.float16)

    def part(p):
        _single(torch)
        q = torch.from_numpy(codes[p]).reshape(-1, k // group, group).float()
        out[p] = (q * torch.from_numpy(scales[p]).float()[..., None]).reshape(-1, k).half()
    Q.each(part, Q.pieces(shape))
    return out


def _build(view, name, read, device, dtype, split=False):
    """The tensor on the device, from what _read returned. split: with deltapack's threads
    instead of PyTorch's."""
    import torch
    e = view.tensors[name]
    if e["kind"] == "raw":
        t = _raw(torch, read, e, device)
        if dtype is not None and e["dtype"] in st.FLOAT_DTYPES:
            t = t.to(dtype)
        return t
    m, k = Q.mat(e["shape"])
    g = Q.Q8_GROUP if e["kind"] == "q8g" else view.group
    codes, scales, layers = read
    if split and not layers and isinstance(codes, np.ndarray):
        return _dequantize(torch, codes, scales, (m, k), g, dtype).reshape(e["shape"])
    if isinstance(codes, np.ndarray):
        qt, stt = torch.from_numpy(codes).to(device), torch.from_numpy(scales).to(device)
    else:
        qt = _unpack4(torch, codes, (m, k), device)
        stt = _upload(torch, scales, "<f2", device)
    qt = qt.reshape(m, k // g, g)
    stt = stt.reshape(m, k // g)
    w = (qt.float() * stt.float()[..., None]).reshape(m, k).half()
    if e["kind"].startswith("q4g+"):
        d = _delta(torch, layers, (m, k), device)
        w = (w.float() + d).half()
    w = w.reshape(e["shape"])
    return w if dtype is None else w.to(dtype)


def _on_cpu(device) -> bool:
    return str(device).split(":")[0] == "cpu"


def tensor(view, name, device="cpu", dtype=None):
    """One tensor as torch: float weights in `dtype` (default: fp16 for 4-bit
    tensors, the stored dtype for raw ones); non-float raw tensors as stored."""
    return _build(view, name, _read(view, name, _on_cpu(device)), device, dtype)


def state_dict(view, device="cpu", dtype=None, progress=None) -> dict:
    """All tensors of `view` as {name: torch.Tensor} on `device`.

    Several threads read. On the CPU they also do the math; a card gets it from this thread
    alone. PyTorch must not split the math of these threads any further: the threads it starts
    for each of them would stay, and the model would then run at half the speed."""
    import torch
    cpu, threads = _on_cpu(device), torch.get_num_threads()

    def build(n, read):
        return _build(view, n, read, device, dtype, split=cpu)

    def one(n, _):
        _single(torch)
        on_device = not cpu and view.tensors[n]["kind"].startswith("q4g")
        if isinstance(view, P.Pack) and not on_device and view.digest(n) != view.tensors[n]["sha256"]:
            raise P.IntegrityError(f"tensor {n}: hash mismatch")
        read = _read(view, n, cpu)
        return build(n, read) if cpu else read

    torch.set_num_threads(1)
    try:
        return P.for_each(sorted(view.tensors), one, {}, progress, "Loading the weights",
                          P._sizes(view.tensors, tensors=view.tensors), cost=16,
                          then=(lambda n, t: t) if cpu else build)
    finally:
        torch.set_num_threads(threads)               # of this thread, and of new ones
