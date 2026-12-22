"""Delta strength and merging (SPEC §4.6).

Strength:  a view of parent + one delta at strength α:  W = P + α·(A − P).
           Low-rank layers the delta adds are scaled exactly (α·U); other changed
           tensors are blended in fp32 and served as fp16 tensors marked "merged"
           (GGUF writes them as Q8_0). Nothing is written to disk.
Merge:     several deltas made for the same parent -> one delta, each at an
           optional strength (default 1: their changes add up). Low-rank layers
           concatenate exactly (the ranks add); other tensors are blended in fp32
           and coded on the parent's grid (grid4 / grid8), or written raw.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from . import files as F
from . import methods as M
from . import pack as P
from . import quant as Q
from . import st


def _to_dtype(w: np.ndarray, dtype: str) -> bytes:
    if dtype == "BF16":
        from .hfout import f32_to_bf16
        return f32_to_bf16(w).tobytes()
    return np.ascontiguousarray(w, st._NP[dtype]).tobytes()


def _scale_lowrank(streams: dict, alpha: float) -> dict:
    u = np.frombuffer(streams["U"], "<f2").astype(np.float32) * np.float32(alpha)
    if not np.isfinite(u.astype(np.float16)).all():
        raise ValueError("strength too large: low-rank values overflow fp16")
    return {"U": u.astype("<f2").tobytes(), "V": streams["V"]}


class Scaled:
    """parent + one delta at strength `alpha`, as a pack view (read-only; `get`
    to a folder, `load`, `chat`, `gguf`). Every tensor is still hash-checked on
    read by the underlying views; `root` is a derived id, not a content hash."""

    def __init__(self, applied, alpha: float):
        if not isinstance(applied, P.Applied):
            raise ValueError("strength needs at least one delta")
        alpha = float(alpha)
        if not np.isfinite(alpha):
            raise ValueError("strength must be a number")
        self.applied, self.alpha = applied, alpha
        self.parent, self.group = applied.parent, applied.group
        self.meta = dict(applied.meta, strength=repr(alpha))
        self.files, self.dtensors, self.dfiles = applied.files, applied.dtensors, applied.dfiles
        self.root = hashlib.sha256(f"{applied.root}:strength={alpha!r}".encode()).hexdigest()
        self.tensors, self.mode, self.unscaled = {}, {}, []
        pt = self.parent.tensors
        for name, e in applied.tensors.items():
            kind = applied.dtensors.get(name, {"kind": "same"})["kind"]
            tag = hashlib.sha256(f"{e['sha256']}:{alpha!r}".encode()).hexdigest()
            if kind == "same" or alpha == 1.0:
                self.tensors[name], self.mode[name] = dict(e), "pass"
            elif name not in pt or list(pt[name]["shape"]) != list(e["shape"]) or (
                    e["kind"] == "raw" and e["dtype"] not in st.FLOAT_DTYPES):
                self.tensors[name], self.mode[name] = dict(e), "pass"   # new/resized: as is
                self.unscaled.append(name)
            elif kind == "lowrank":
                self.tensors[name], self.mode[name] = dict(e, sha256=tag), "lowrank"
            else:
                pe = pt[name]
                dt = pe["dtype"] if pe["kind"] == "raw" else "F16"
                self.tensors[name] = {"kind": "raw", "dtype": dt, "shape": e["shape"],
                                      "sha256": tag, "merged": True}
                self.mode[name] = "blend"
        self._cache = (None, None)

    def file_bytes(self, name) -> bytes:
        return self.applied.file_bytes(name)

    def _pass(self, name, fn, *a):
        if self.mode[name] == "blend":
            raise st.FormatError(f"tensor {name}: blended by strength, read it as raw")
        return getattr(self.applied, fn)(name, *a)

    def q4g(self, name):
        return self._pass(name, "q4g")

    def q8g(self, name):
        return self._pass(name, "q8g")

    def layers(self, name):
        layers = self._pass(name, "layers")
        if self.mode[name] == "lowrank":
            kind, streams, meta = layers[-1]
            layers = layers[:-1] + [(kind, _scale_lowrank(streams, self.alpha), meta)]
        return layers

    def raw(self, name) -> bytes:
        if self.mode[name] != "blend":
            return self.applied.raw(name)
        if self._cache[0] == name:
            return self._cache[1]
        e = self.tensors[name]
        p = self.parent.tensor_f32(name).astype(np.float32)
        a = self.applied.tensor_f32(name).astype(np.float32)
        out = _to_dtype((p + np.float32(self.alpha) * (a - p)).reshape(e["shape"]), e["dtype"])
        self._cache = (name, out)
        return out

    def delta_f32(self, name):
        return P._sum_layers(self.layers(name), self.tensors[name]["shape"])

    def tensor_f16(self, name):
        e, mode = self.tensors[name], self.mode[name]
        if mode == "pass":
            return self.applied.tensor_f16(name)
        if mode == "lowrank":
            q, s = self.applied.q4g(name)
            return M.materialize(q, s, self.group, self.delta_f32(name)).reshape(e["shape"])
        return np.frombuffer(self.raw(name), st._NP[e["dtype"]]).reshape(e["shape"])

    def tensor_f32(self, name):
        e = self.tensors[name]
        return P._as_f32(name, self.tensor_f16(name), e["dtype"] if e["kind"] == "raw" else None)

    def digest(self, name):
        self.applied.digest(name)
        return self.tensors[name]["sha256"]

    def verify(self):
        self.applied.verify()


def with_strength(view, strength):
    """The view with its last delta at `strength` (None or 1: unchanged)."""
    if strength is None or float(strength) == 1.0:
        return view
    return Scaled(view, strength)


# ------------------------------------------------------------------- merge

def merge(parent, deltas, out_path: str, strengths=None, target_id: str = "",
          parent_id: str = "", codec: str = "lzma", progress=None) -> dict:
    """Write one delta pack equal to `deltas` (each made for `parent`, a pack path
    or view) applied together, delta i at strengths[i] (default 1)."""
    parent = P.Pack(parent) if isinstance(parent, str) else parent
    if not deltas or (len(deltas) < 2 and strengths is None):
        raise ValueError("merge needs two or more deltas, or one with a strength")
    strengths = [1.0] * len(deltas) if strengths is None else [float(a) for a in strengths]
    if len(strengths) != len(deltas):
        raise ValueError(f"{len(strengths)} strengths for {len(deltas)} deltas")
    views = [P.Applied(parent, d) for d in deltas]
    g = parent.group
    names = sorted(set(parent.tensors).union(*(v.dtensors for v in views)))
    entries, meta_t, counts = st.Writer(out_path), {}, {}
    try:
        for i, name in enumerate(names):
            if progress:
                progress(i, len(names), name)
            meta_t[name] = _merge_tensor(name, parent, views, strengths, g, entries, codec)
            k = meta_t[name]["kind"]
            counts[k] = counts.get(k, 0) + 1
        files_meta, files_out, notes = _merge_files(parent, views, entries)
        out_digests = {n: m["sha256_out"] for n, m in meta_t.items() if m["kind"] != "deleted"}
        meta = {"format": P.MDP, "base_root_sha256": parent.root, "group_size": g,
                "target_id": target_id or " + ".join(v.meta.get("target_id") or "?" for v in views),
                "parent_id": parent_id or P._label(parent), "method": "merge",
                "merged_from": json.dumps([{"target_id": v.meta.get("target_id", ""),
                                            "root": v.root, "strength": a}
                                           for v, a in zip(views, strengths)]),
                "kinds": json.dumps(counts),
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "tensors": json.dumps(meta_t, sort_keys=True),
                "root_sha256_out": P.root_hash(out_digests),
                "files": json.dumps(files_meta, sort_keys=True),
                "files_root_out": P.root_hash(files_out),
                **{k: views[0].meta[k] for k in ("weights_name", "source_dtype")
                   if k in views[0].meta}}
        entries.close(meta)
    except BaseException:
        entries.abort()
        raise
    P.Applied(parent, out_path).verify()          # self-check: every tensor and the root
    return {"meta": meta, "file_notes": notes}


def v_digest(v, name) -> str:
    return v.tensors[name]["sha256"]


def _copy_entry(name, v, entries) -> dict:
    """A new or resized tensor taken whole from one delta."""
    e = v.tensors[name]
    if e["kind"] == "raw":
        out = P._raw_entry(name, e["dtype"], e["shape"], v.raw(name), entries)
    elif e["kind"] == "q8g":
        out = P._q8g_entry(name, e["shape"], *v.q8g(name), entries)
    elif e["kind"] == "q4g":
        out = P._q4g_entry(name, e["shape"], *v.q4g(name), v.group, entries)
    else:
        raise ValueError(f"{name}: can't merge a new tensor with layers")
    out["sha256_out"] = out.pop("sha256")
    return out


def _merge_tensor(name, parent, views, strengths, g, entries, codec) -> dict:
    pe = parent.tensors.get(name)
    kinds = [v.dtensors.get(name, {"kind": "same"})["kind"] for v in views]
    changed = [i for i, k in enumerate(kinds) if k != "same" and not (
        pe is not None and k != "deleted" and v_digest(views[i], name) == pe["sha256"])]
    if not changed:
        return {"kind": "same", "sha256_out": pe["sha256"]}
    if any(kinds[i] == "deleted" for i in changed):
        if all(kinds[i] == "deleted" for i in changed):
            return {"kind": "deleted"}
        raise ValueError(f"{name}: one delta deletes this tensor and another changes it")
    shapes = {tuple(views[i].tensors[name]["shape"]) for i in changed}
    if pe is None or shapes != {tuple(pe["shape"])}:
        if len(changed) > 1:
            raise ValueError(f"{name}: one delta adds or resizes this tensor and another "
                             "changes it too")
        i = changed[0]
        if strengths[i] != 1.0:
            raise ValueError(f"{name}: a new or resized tensor can't take strength "
                             f"{strengths[i]:g}; give that delta strength 1")
        return _copy_entry(name, views[i], entries)
    if all(kinds[i] == "lowrank" for i in changed) and pe["kind"].startswith("q4g"):
        if len(P.layers_of(pe)) >= P.MAX_LAYERS:
            raise ValueError(f"{name}: parent already has {P.MAX_LAYERS} layers")
        us, vs = [], []
        for i in changed:
            kind, streams, meta = views[i].layers(name)[-1]
            r = int(meta["rank"])
            m, n = Q.mat(pe["shape"])
            us.append(np.frombuffer(_scale_lowrank(streams, strengths[i])["U"], "<f2").reshape(m, r))
            vs.append(np.frombuffer(streams["V"], "<f2").reshape(r, n))
        streams = {"U": np.ascontiguousarray(np.concatenate(us, axis=1)).astype("<f2").tobytes(),
                   "V": np.ascontiguousarray(np.concatenate(vs, axis=0)).astype("<f2").tobytes()}
        dmeta = {"rank": sum(u.shape[1] for u in us)}
        for k, b in streams.items():
            entries[f"{name}::d::{k}"] = P._u8(b)
        return {"kind": "lowrank", "shape": list(pe["shape"]), "delta_meta": dmeta,
                "streams": sorted(streams), "payload_sha256": P._stream_hash(streams),
                "sha256_out": M.digest_unmerged("lowrank", pe["sha256"], streams, dmeta)}
    # blend in fp32: W = P + Σ αᵢ (Aᵢ − P)
    p = parent.tensor_f32(name).astype(np.float32).reshape(Q.mat(pe["shape"])
                                                           if pe["kind"] != "raw" else pe["shape"])
    w = p.copy()
    for i in changed:
        w += np.float32(strengths[i]) * (views[i].tensor_f32(name).reshape(p.shape) - p)
    if pe["kind"] == "q8g":
        qB, sB = parent.q8g(name)
        streams = Q.grid8_encode(qB, sB, w, codec=codec)
        q, s = Q.grid8_apply(qB, sB, streams)
        for k, b in streams.items():
            entries[f"{name}::{k}"] = P._u8(b)
        return {"kind": "grid8", "shape": list(pe["shape"]), "payload_sha256": P._stream_hash(streams),
                "sha256_out": Q.digest_q8g(pe["shape"], q, s)}
    if pe["kind"].startswith("q4g"):
        qB, sB = parent.q4g(name)
        streams = Q.grid_encode(qB, sB, w, g, codec=codec)
        q, s = Q.grid_apply(qB, sB, streams, g)
        for k, b in streams.items():
            entries[f"{name}::{k}"] = P._u8(b)
        return {"kind": "grid4", "shape": list(pe["shape"]), "payload_sha256": P._stream_hash(streams),
                "sha256_out": Q.digest_q4g(pe["shape"], q, s, g)}
    if pe["dtype"] not in st.FLOAT_DTYPES:
        raise ValueError(f"{name}: more than one delta changes this non-float tensor")
    out = P._raw_entry(name, pe["dtype"], pe["shape"], _to_dtype(w, pe["dtype"]), entries)
    out["sha256_out"] = out.pop("sha256")
    return out


def _merge_files(parent, views, entries):
    """Model files: a file changed by one delta comes from it; changed by several,
    the last one's version wins (returned as notes)."""
    names = set(getattr(parent, "files", {})).union(*(v.files for v in views))
    files_meta, files_out, notes = {}, {}, []
    pf = getattr(parent, "files", {})
    for fname in sorted(names):
        versions = [(i, v.files.get(fname)) for i, v in enumerate(views)
                    if v.files.get(fname) != pf.get(fname)]
        if not versions:
            files_meta[fname] = {"kind": "same", "sha256": pf[fname]}
            files_out[fname] = pf[fname]
            continue
        if len({h for _, h in versions}) > 1:
            notes.append(fname)
        i, h = versions[-1]
        if h is None:
            files_meta[fname] = {"kind": "deleted"}
            continue
        F.check_name(fname)
        entries[F.PREFIX + fname] = P._u8(views[i].file_bytes(fname))
        files_meta[fname] = {"kind": "new", "sha256": h}
        files_out[fname] = h
    return files_meta, files_out, notes
