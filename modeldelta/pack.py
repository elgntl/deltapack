"""Base packs (.mbp), delta packs (.mdp), apply and verify (SPEC §4)."""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from . import methods as M
from . import quant as Q
from . import st

MBP, MDP = "MBP1", "MDP1"


class IntegrityError(Exception):
    pass


def _malformed(fn):
    """Structural surprises in untrusted metadata become FormatError."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kw):
        try:
            return fn(*args, **kw)
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as e:
            raise st.FormatError(f"malformed pack: {type(e).__name__}: {e}") from None
    return wrapper


def _cleanup_on_error(fn):
    """If packing/applying fails, leave no partial output or temp files."""
    import functools
    import os

    @functools.wraps(fn)
    def wrapper(*args, **kw):
        out = kw.get("out_path") or args[2 if fn.__name__ != "pack_base" else 1]
        try:
            return fn(*args, **kw)
        except BaseException:
            for p in (out + ".data.tmp", out + ".tmp"):
                if os.path.exists(p):
                    os.remove(p)
            raise
    return wrapper


def root_hash(digests: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(digests):
        h.update(name.encode() + b"\0" + digests[name].encode() + b"\n")
    return h.hexdigest()


def _u8(b: bytes):
    return ("U8", (len(b),), b)


_stream_hash = M.stream_hash


# ---------------------------------------------------------------- base pack

def _q4g_entry(name, shape, q, s, group, entries):
    entries[f"{name}::codes"] = _u8(Q.pack_nibbles(q))
    entries[f"{name}::scales"] = _u8(np.ascontiguousarray(s, "<f2").tobytes())
    return {"kind": "q4g", "shape": list(shape), "sha256": Q.digest_q4g(shape, q, s, group)}


def _raw_entry(name, dtype, shape, data, entries):
    entries[f"{name}::raw"] = _u8(data)
    return {"kind": "raw", "dtype": dtype, "shape": list(shape),
            "sha256": Q.digest_raw(dtype, shape, data)}


def _calib_info(hess, calib_path):
    if hess is None:
        return {}
    info = {"calibrated": True, "calibrated_tensors": len(hess)}
    if calib_path:
        from .tlm import file_sha256
        info["calibration_sha256"] = file_sha256(calib_path)
    return {"calibration": json.dumps(info)}


@_cleanup_on_error
def pack_base(model_path: str, out_path: str, group: int = 64, source: str = "",
              hess: dict | None = None, calib_path: str | None = None, log=None) -> dict:
    """hess: name -> XᵀX/N of the layer input; when given, codes are chosen by
    GPTQ on the q4g scale grid (calibrated base, same format)."""
    model = st.open_model(model_path)
    entries, meta_t = st.Writer(out_path), {}
    for name in sorted(model):
        t = model[name].get(name)
        if Q.eligible(t.shape, t.dtype, group):
            w = st.to_f32(t).reshape(Q.mat(t.shape))
            q, s = Q.quantize(w, group)
            if hess is not None and name in hess:
                from .calib import gptq_codes
                q = gptq_codes(w, s, hess[name], group)
                if log:
                    log(f"gptq {name}")
            meta_t[name] = _q4g_entry(name, t.shape, q, s, group, entries)
        else:
            meta_t[name] = _raw_entry(name, t.dtype, t.shape, model[name].get_bytes(name), entries)
    meta = {"format": MBP, "quant": "q4g", "group_size": group, "source": source,
            "tensors": json.dumps(meta_t, sort_keys=True),
            "root_sha256": root_hash({n: m["sha256"] for n, m in meta_t.items()}),
            **_calib_info(hess, calib_path)}
    entries.close(meta)
    return meta


def _as_f32(name, arr, raw_dtype):
    if raw_dtype is None:
        return arr.astype(np.float32)
    return st.to_f32(st.TensorRef(name, raw_dtype, arr.shape, arr))


class Pack:
    """A loaded .mbp (base or applied fine-tune)."""

    @_malformed
    def __init__(self, path: str):
        self.f = st.SafeFile(path)
        m = self.f.metadata
        if m.get("format") != MBP:
            raise st.FormatError(f"{path}: not an {MBP} pack")
        self.group = int(m["group_size"])
        self.tensors = json.loads(m["tensors"])
        self.root = m["root_sha256"]
        self.meta = m

    def q4g(self, name):
        shape = Q.mat(self.tensors[name]["shape"])
        q = Q.unpack_nibbles(self.f.get_bytes(f"{name}::codes"), shape)
        s = np.frombuffer(self.f.get_bytes(f"{name}::scales"), "<f2").reshape(
            shape[0], shape[1] // self.group)
        return q, s

    def raw(self, name) -> bytes:
        return self.f.get_bytes(f"{name}::raw")

    def delta_streams(self, name) -> dict:
        m = self.tensors[name]
        return {k: self.f.get_bytes(f"{name}::d::{k}") for k in m["streams"]}

    def delta_f32(self, name) -> np.ndarray:
        """Unmerged delta Δ̂ of a q4g+<method> tensor (what an adapter kernel adds)."""
        m = self.tensors[name]
        return M.decode(m["kind"][4:], self.delta_streams(name), Q.mat(m["shape"]), m["delta_meta"])

    def tensor_f16(self, name) -> np.ndarray:
        """Dequantized weights (q4g), materialized base+delta, or the raw tensor."""
        m = self.tensors[name]
        if m["kind"] == "q4g":
            return Q.dequant(*self.q4g(name), self.group).reshape(m["shape"])
        if m["kind"].startswith("q4g+"):
            return M.materialize(*self.q4g(name), self.group,
                                 self.delta_f32(name)).reshape(m["shape"])
        arr = np.frombuffer(self.raw(name), st._NP[m["dtype"]]).reshape(m["shape"])
        return arr

    def tensor_f32(self, name) -> np.ndarray:
        m = self.tensors[name]
        return _as_f32(name, self.tensor_f16(name), m["dtype"] if m["kind"] == "raw" else None)

    @_malformed
    def verify(self) -> None:
        digests = {}
        for name, m in self.tensors.items():
            if m["kind"] == "q4g":
                d = Q.digest_q4g(m["shape"], *self.q4g(name), self.group)
            elif m["kind"].startswith("q4g+"):
                bd = Q.digest_q4g(m["shape"], *self.q4g(name), self.group)
                if bd != m["base_sha256"]:
                    raise IntegrityError(f"tensor {name}: base part hash mismatch")
                d = M.digest_unmerged(m["kind"][4:], bd, self.delta_streams(name), m["delta_meta"])
            else:
                d = Q.digest_raw(m["dtype"], m["shape"], self.raw(name))
            if d != m["sha256"]:
                raise IntegrityError(f"tensor {name}: hash mismatch")
            digests[name] = d
        if root_hash(digests) != self.root:
            raise IntegrityError("root hash mismatch")


# --------------------------------------------------------------- delta pack

@_cleanup_on_error
def pack_delta(base_pack: str, finetune_path: str, out_path: str,
               target_id: str = "", parent_id: str = "", method: str = "grid4",
               base_weights: str | None = None, opt: M.Options | None = None,
               log=None, hess: dict | None = None, calib_path: str | None = None) -> dict:
    """method: grid4 | lowrank | sign1 | auto (SPEC §3.4).
    lowrank/sign1/auto need base_weights (the original, unquantized base).
    hess: name -> XᵀX/N of the fine-tune's layer inputs (from `mdelta calibrate`);
    when given every method minimizes output error instead of weight error."""
    if method not in M.METHODS:
        raise ValueError(f"unknown method {method}; choose from {M.METHODS}")
    if method != "grid4" and not base_weights:
        raise ValueError(f"method {method} needs the original base weights (--base-weights)")
    opt = opt or M.Options()
    base = Pack(base_pack)
    g = base.group
    ft = st.open_model(finetune_path)
    bw = st.open_model(base_weights) if base_weights else None
    entries, meta_t, counts = st.Writer(out_path), {}, {}
    for name in sorted(set(ft) | set(base.tensors)):
        if name not in ft:
            meta_t[name] = {"kind": "deleted"}
            continue
        t = ft[name].get(name)
        bm = base.tensors.get(name)
        same_shape = bm is not None and tuple(bm["shape"]) == t.shape
        if (bw is not None and same_shape and name in bw
                and bw[name].entries[name][0] == t.dtype
                and bw[name].get_bytes(name) == ft[name].get_bytes(name)):
            meta_t[name] = {"kind": "same", "sha256_out": bm["sha256"]}
        elif same_shape and bm["kind"] == "q4g" and t.dtype in st.FLOAT_DTYPES:
            mshape = Q.mat(t.shape)
            f32 = st.to_f32(t).reshape(mshape)
            use_grid4, d, plan = method == "grid4", None, None
            if method == "auto":
                if name not in bw or tuple(bw[name].get(name).shape) != t.shape:
                    raise ValueError(f"{name}: missing or reshaped in --base-weights")
                d = f32 - st.to_f32(bw[name].get(name)).reshape(mshape)
                choice, plan = M.auto_choice(d, opt, (hess or {}).get(name))
                use_grid4 = choice == "grid4"
            if use_grid4:
                qB, sB = base.q4g(name)
                if hess is not None and name in hess:
                    from .calib import gptq_codes
                    plan = Q.grid_plan(sB, f32, g)
                    streams = Q.grid_encode(qB, sB, f32, g, codec=opt.codec,
                                            qF=gptq_codes(f32, plan[1], hess[name], g), plan=plan)
                else:
                    streams = Q.grid_encode(qB, sB, f32, g, codec=opt.codec)
                q, s = Q.grid_apply(qB, sB, streams, g)  # encoder self-check
                for k, v in streams.items():
                    entries[f"{name}::{k}"] = _u8(v)
                meta_t[name] = {"kind": "grid4", "shape": list(t.shape),
                                "payload_sha256": _stream_hash(streams),
                                "sha256_out": Q.digest_q4g(t.shape, q, s, g)}
            else:
                if d is None:
                    if name not in bw or tuple(bw[name].get(name).shape) != t.shape:
                        raise ValueError(f"{name}: missing or reshaped in --base-weights")
                    d = f32 - st.to_f32(bw[name].get(name)).reshape(mshape)
                d_fit = (f32 - base.tensor_f16(name).astype(np.float32).reshape(mshape)
                         if opt.absorb else None)
                H = (hess or {}).get(name)
                if plan is not None:
                    kind, streams, dmeta = M.encode_auto(d, opt, plan, H=H, d_fit=d_fit)
                else:
                    kind, streams, dmeta = M.encode(method, d, opt, H=H, d_fit=d_fit)
                for k, v in streams.items():
                    entries[f"{name}::d::{k}"] = _u8(v)
                meta_t[name] = {"kind": kind, "shape": list(t.shape), "delta_meta": dmeta,
                                "streams": sorted(streams),
                                "payload_sha256": _stream_hash(streams),
                                "sha256_out": M.digest_unmerged(kind, bm["sha256"], streams, dmeta)}
        else:
            data = ft[name].get_bytes(name)
            if bm and bm["kind"] == "raw" and bm["dtype"] == t.dtype \
                    and same_shape and base.raw(name) == data:
                meta_t[name] = {"kind": "same", "sha256_out": bm["sha256"]}
            else:
                if Q.eligible(t.shape, t.dtype, g):  # new or reshaped 2-D tensor
                    q, s = Q.quantize(st.to_f32(t).reshape(Q.mat(t.shape)), g)
                    e = _q4g_entry(name, t.shape, q, s, g, entries)
                else:
                    e = _raw_entry(name, t.dtype, t.shape, data, entries)
                e["sha256_out"] = e.pop("sha256")
                meta_t[name] = e
        kind = meta_t[name]["kind"]
        counts[kind] = counts.get(kind, 0) + 1
        if log:
            log(f"{name:60s} {kind}" + (f" rank={meta_t[name]['delta_meta']['rank']}"
                                         if kind == "lowrank" else ""))
    out_digests = {n: m["sha256_out"] for n, m in meta_t.items() if m["kind"] != "deleted"}
    meta = {"format": MDP, "base_root_sha256": base.root, "group_size": g,
            "target_id": target_id, "parent_id": parent_id, "method": method,
            "options": json.dumps(vars(opt)), "kinds": json.dumps(counts),
            **_calib_info(hess, calib_path),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tensors": json.dumps(meta_t, sort_keys=True),
            "root_sha256_out": root_hash(out_digests)}
    entries.close(meta)
    return meta


@_cleanup_on_error
@_malformed
def apply_delta(base_pack: str, delta_pack: str, out_path: str) -> dict:
    """base.mbp + ft.mdp -> ft.mbp. Every tensor is verified before publish."""
    base = Pack(base_pack)
    d = st.SafeFile(delta_pack)
    m = d.metadata
    if m.get("format") != MDP:
        raise st.FormatError(f"{delta_pack}: not an {MDP} pack")
    if m["base_root_sha256"] != base.root:
        raise IntegrityError("delta was made for a different base pack")
    g = base.group
    if int(m["group_size"]) != g:
        raise IntegrityError("group size mismatch")
    tmeta = json.loads(m["tensors"])
    entries, out_t = st.Writer(out_path), {}
    for name, tm in sorted(tmeta.items()):
        kind = tm["kind"]
        if kind == "deleted":
            continue
        if kind == "grid4":
            streams = {k: d.get_bytes(f"{name}::{k}")
                       for k in ("mask", "vals", "esc_idx", "esc_scale", "esc_codes")}
            if _stream_hash(streams) != tm["payload_sha256"]:
                raise IntegrityError(f"tensor {name}: payload hash mismatch")
            q, s = Q.grid_apply(*base.q4g(name), streams, g)
            e = _q4g_entry(name, tm["shape"], q, s, g, entries)
        elif kind in M.UNMERGED:
            streams = {k: d.get_bytes(f"{name}::d::{k}") for k in tm["streams"]}
            if _stream_hash(streams) != tm["payload_sha256"]:
                raise IntegrityError(f"tensor {name}: payload hash mismatch")
            M.decode(kind, streams, Q.mat(tm["shape"]), tm["delta_meta"])  # structural check
            qB, sB = base.q4g(name)
            e = _q4g_entry(name, tm["shape"], qB, sB, g, entries)
            for k, v in streams.items():
                entries[f"{name}::d::{k}"] = _u8(v)
            e.update({"kind": "q4g+" + kind, "base_sha256": e["sha256"],
                      "delta_meta": tm["delta_meta"], "streams": sorted(streams),
                      "sha256": M.digest_unmerged(kind, e["sha256"], streams, tm["delta_meta"])})
        elif kind == "same":
            bm = base.tensors[name]
            if bm["kind"] == "q4g":
                e = _q4g_entry(name, bm["shape"], *base.q4g(name), g, entries)
            else:
                e = _raw_entry(name, bm["dtype"], bm["shape"], base.raw(name), entries)
        elif kind == "q4g":
            shape = Q.mat(tm["shape"])
            q = Q.unpack_nibbles(d.get_bytes(f"{name}::codes"), shape)
            s = np.frombuffer(d.get_bytes(f"{name}::scales"), "<f2").reshape(
                shape[0], shape[1] // g)
            e = _q4g_entry(name, tm["shape"], q, s, g, entries)
        elif kind == "raw":
            e = _raw_entry(name, tm["dtype"], tm["shape"], d.get_bytes(f"{name}::raw"), entries)
        else:
            raise st.FormatError(f"tensor {name}: unknown kind {kind}")
        if e["sha256"] != tm["sha256_out"]:
            raise IntegrityError(f"tensor {name}: output hash mismatch")
        out_t[name] = e
    root = root_hash({n: e["sha256"] for n, e in out_t.items()})
    if root != m["root_sha256_out"]:
        raise IntegrityError("output root hash mismatch")
    meta = {"format": MBP, "quant": "q4g", "group_size": g,
            "source": m.get("target_id", ""), "tensors": json.dumps(out_t, sort_keys=True),
            "root_sha256": root}
    entries.close(meta)
    return meta


class Applied:
    """base.mbp + ft.mdp read lazily, one tensor at a time, without writing ft.mbp.

    Each tensor is checked against the delta's sha256_out as it is read (the root hash
    is only known to hold once every tensor has been read; `verify()` reads them all)."""

    def __init__(self, base_pack: str, delta_pack: str):
        self.base = Pack(base_pack)
        self.d = st.SafeFile(delta_pack)
        m = self.d.metadata
        if m.get("format") != MDP:
            raise st.FormatError(f"{delta_pack}: not an {MDP} pack")
        if m["base_root_sha256"] != self.base.root:
            raise IntegrityError("delta was made for a different base pack")
        self.g = self.base.group
        self.meta = m
        self.tensors = {n: tm for n, tm in json.loads(m["tensors"]).items()
                        if tm["kind"] != "deleted"}

    def _check(self, name, digest):
        if digest != self.tensors[name]["sha256_out"]:
            raise IntegrityError(f"tensor {name}: output hash mismatch")
        return digest

    def digest_and_f16(self, name):
        tm, g, d = self.tensors[name], self.g, self.d
        kind = tm["kind"]
        if kind == "same":
            bm = self.base.tensors[name]
            return self._check(name, bm["sha256"]), self.base.tensor_f16(name)
        if kind == "grid4":
            streams = {k: d.get_bytes(f"{name}::{k}")
                       for k in ("mask", "vals", "esc_idx", "esc_scale", "esc_codes")}
            q, s = Q.grid_apply(*self.base.q4g(name), streams, g)
            dg = self._check(name, Q.digest_q4g(tm["shape"], q, s, g))
            return dg, Q.dequant(q, s, g).reshape(tm["shape"])
        if kind in M.UNMERGED:
            streams = {k: d.get_bytes(f"{name}::d::{k}") for k in tm["streams"]}
            qB, sB = self.base.q4g(name)
            dg = self._check(name, M.digest_unmerged(
                kind, Q.digest_q4g(tm["shape"], qB, sB, g), streams, tm["delta_meta"]))
            dh = M.decode(kind, streams, Q.mat(tm["shape"]), tm["delta_meta"])
            return dg, M.materialize(qB, sB, g, dh).reshape(tm["shape"])
        if kind == "q4g":
            shape = Q.mat(tm["shape"])
            q = Q.unpack_nibbles(d.get_bytes(f"{name}::codes"), shape)
            s = np.frombuffer(d.get_bytes(f"{name}::scales"), "<f2").reshape(
                shape[0], shape[1] // g)
            dg = self._check(name, Q.digest_q4g(tm["shape"], q, s, g))
            return dg, Q.dequant(q, s, g).reshape(tm["shape"])
        if kind == "raw":
            data = d.get_bytes(f"{name}::raw")
            dg = self._check(name, Q.digest_raw(tm["dtype"], tm["shape"], data))
            return dg, np.frombuffer(data, st._NP[tm["dtype"]]).reshape(tm["shape"])
        raise st.FormatError(f"tensor {name}: unknown kind {kind}")

    def tensor_f16(self, name):
        """Dequantized/materialized weights (raw tensors in their own dtype)."""
        return self.digest_and_f16(name)[1]

    def raw_dtype(self, name):
        tm = self.tensors[name]
        if tm["kind"] == "raw":
            return tm["dtype"]
        if tm["kind"] == "same" and self.base.tensors[name]["kind"] == "raw":
            return self.base.tensors[name]["dtype"]
        return None

    def tensor_f32(self, name):
        return _as_f32(name, self.tensor_f16(name), self.raw_dtype(name))

    def verify(self):
        digests = {n: self.digest_and_f16(n)[0] for n in self.tensors}
        if root_hash(digests) != self.meta["root_sha256_out"]:
            raise IntegrityError("output root hash mismatch")


@_malformed
def verify_delta(path: str) -> dict:
    """Check a .mdp on its own: format, and every tensor's payload hash."""
    d = st.SafeFile(path)
    m = d.metadata
    if m.get("format") != MDP:
        raise st.FormatError(f"{path}: not an {MDP} pack")
    tmeta = json.loads(m["tensors"])
    for name, tm in tmeta.items():
        if tm["kind"] in ("grid4", *M.UNMERGED):
            keys = tm.get("streams") or ["mask", "vals", "esc_idx", "esc_scale", "esc_codes"]
            pre = f"{name}::d::" if tm["kind"] in M.UNMERGED else f"{name}::"
            if _stream_hash({k: d.get_bytes(pre + k) for k in keys}) != tm["payload_sha256"]:
                raise IntegrityError(f"tensor {name}: payload hash mismatch")
    return {"tensors": len(tmeta), "base_root_sha256": m["base_root_sha256"]}
