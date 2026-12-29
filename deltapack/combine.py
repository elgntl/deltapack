"""Delta strength and merging (SPEC §4.6).

Strength:  a view of parent + one delta at strength α:  W = P + α·(A − P).
           Low-rank layers the delta adds are scaled exactly (α·U); other changed
           tensors are blended in fp32 and served as fp16 tensors marked "merged"
           (GGUF writes them as Q8_0). Nothing is written to disk.
Merge:     several deltas made for the same parent -> one delta, each at an
           optional strength (default 1: their changes add up). A tensor that one
           delta changes, at strength 1, is copied as it is. Low-rank and sparse
           layers add exactly (the ranks add); other tensors are blended in fp32
           and coded on the parent's grid (grid4 / grid8), rounded so that each
           delta's change arrives at its strength (quant.merged_codes), or written raw.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time

import numpy as np

from . import fine
from . import gpu
from . import methods as M
from . import pack as P
from . import patches as X
from . import quant as Q
from . import st
from .work import at, each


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
        self.tensors, self.mode, self.unscaled, self.same_as = {}, {}, [], {}
        pt = self.parent.tensors
        for name, e in applied.tensors.items():
            kind = applied.dtensors.get(name, {"kind": "same"})["kind"]
            tag = hashlib.sha256(f"{e['sha256']}:{alpha!r}".encode()).hexdigest()
            if kind == "same" or alpha == 1.0:
                self.tensors[name], self.mode[name] = dict(e), "pass"
            elif kind == "copy" and name not in pt:      # the parent shares one table: so does this
                self.same_as[name] = applied.dtensors[name]["of"]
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
        for name, of in self.same_as.items():
            self.tensors[name], self.mode[name] = dict(self.tensors[of]), self.mode[of]
        self._last = threading.local()

    def file_bytes(self, name) -> bytes:
        return self.applied.file_bytes(name)

    def _pass(self, name, fn, *a):
        if self.mode[name] == "blend":
            raise st.FormatError(f"tensor {name}: blended by strength, read it as raw")
        name = self.same_as.get(name, name)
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
        name = self.same_as.get(name, name)
        if self.mode[name] != "blend":
            return self.applied.raw(name)
        if getattr(self._last, "name", None) == name:
            return self._last.value
        e = self.tensors[name]
        p = self.parent.tensor_f32(name).astype(np.float32)
        a = self.applied.tensor_f32(name).astype(np.float32)
        out = _to_dtype((p + np.float32(self.alpha) * (a - p)).reshape(e["shape"]), e["dtype"])
        self._last.name, self._last.value = name, out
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

    def verify(self, progress=None):
        self.applied.verify(progress)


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
    copied = {n for v in views for n, m in v.dtensors.items() if m["kind"] == "copy"}
    names = sorted(set(parent.tensors).union(*(v.dtensors for v in views)),
                   key=lambda n: (n in copied, n))       # a copy after what it repeats
    entries, counts, lost = st.Writer(out_path), {}, []
    shapes = {n: t for v in (parent, *views) for n, t in v.tensors.items()}
    try:
        def one(name, new):
            return _merge_tensor(name, parent, views, strengths, g, new, codec, lost)

        sizes = P._sizes(names, tensors=shapes)
        gpu.start(sum(sizes.values()), progress)
        meta_t = P.for_each([n for n in names if n not in copied], one, entries, progress,
                            "Merging", sizes, cost=24)
        for name in names:
            if name in copied:
                meta_t[name] = _merge_copy(name, parent, views, strengths, meta_t) or \
                    one(name, entries)
            k = meta_t[name]["kind"]
            counts[k] = counts.get(k, 0) + 1
        entries.saving(progress)
        files_meta, notes = _merge_files(parent, views, entries)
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
                **files_meta,
                **{k: views[0].meta[k] for k in ("weights_name", "source_dtype")
                   if k in views[0].meta}}
        entries.close(meta, progress)
    except BaseException:
        entries.abort()
        raise
    P.Applied(parent, out_path).verify(progress)  # self-check: every tensor and the root
    return {"meta": meta, "file_notes": notes, "lost": sorted(lost)}


def v_digest(v, name) -> str:
    return v.tensors[name]["sha256"]


_STREAMS = {"raw": ("raw",), "q4g": ("codes", "scales"), "q8g": ("codes8", "scales"),
            "grid4": P._GRID4_KEYS, "grid8": Q.GRID8_KEYS}


def _copy_entry(name, v, entries) -> dict:
    """A tensor only one delta changes: its entry and streams, as they are."""
    tm = v.dtensors[name]
    keys = _STREAMS.get(tm["kind"]) or tm["streams"]
    pre = f"{name}::d::" if tm["kind"] in M.UNMERGED else f"{name}::"
    for k in keys:
        entries[pre + k] = P._u8(v.d.get_bytes(pre + k))
    return dict(tm)


_LAYERS = ("lowrank", *X.RESIDUAL)            # layers that add up without rounding


def _add_layers(name, parent, views, strengths, changed, kinds, entries) -> dict | None:
    """The added-up change as one exact layer: low-rank factors side by side, single
    weights summed. None if new codes in one of the deltas change too many weights."""
    pe = parent.tensors[name]
    m, n = Q.mat(pe["shape"])
    us, vs, rest, codes = [], [], None, False
    for i in changed:
        if kinds[i] in _LAYERS:
            _, streams, meta = views[i].layers(name)[-1]
            if "U" in streams:
                r = int(meta["rank"])
                us.append(np.frombuffer(_scale_lowrank(streams, strengths[i])["U"], "<f2").reshape(m, r))
                vs.append(np.frombuffer(streams["V"], "<f2").reshape(r, n))
            if "idx" in streams:
                rest = np.zeros(m * n, np.float32) if rest is None else rest
                pos, vals = X.residual_parts(streams, (m, n), meta)
                rest[pos] += np.float32(strengths[i]) * vals.astype(np.float32)
        else:
            rest = np.zeros(m * n, np.float32) if rest is None else rest
            rest += np.float32(strengths[i]) * (
                _exact(views[i], name) - _exact(parent, name)).reshape(-1)
            codes = True
    if codes and np.count_nonzero(rest) > rest.size / 8:
        return None
    streams, dmeta = {}, {}
    if us:
        streams = {"U": np.ascontiguousarray(np.concatenate(us, axis=1)).astype("<f2").tobytes(),
                   "V": np.ascontiguousarray(np.concatenate(vs, axis=0)).astype("<f2").tobytes()}
        dmeta = {"rank": sum(u.shape[1] for u in us)}
    if rest is not None:
        extra, count = X.residual(rest)
        streams.update(extra)
        dmeta.update(count)
    kind = "lowrank" if rest is None else "lowrank+sparse" if us else "sparse"
    for k, b in streams.items():
        entries[f"{name}::d::{k}"] = P._u8(b)
    return {"kind": kind, "shape": list(pe["shape"]), "delta_meta": dmeta,
            "streams": sorted(streams), "payload_sha256": P._stream_hash(streams),
            "sha256_out": M.digest_unmerged(kind, pe["sha256"], streams, dmeta)}


def _merge_copy(name, parent, views, strengths, done) -> dict | None:
    """The merged entry of a table that is stored as a copy, if it still is one."""
    own = parent.tensors.get(name)
    changes = [(v.dtensors[name], a) for v, a in zip(views, strengths) if name in v.dtensors
               and not (own and v.dtensors[name].get("sha256_out") == own["sha256"])]
    of = changes[0][0].get("of") if changes else None
    if of is None or any(m.get("of") != of for m, _ in changes) or done[of]["kind"] == "deleted":
        return None
    # With no such table in the parent, the parent uses `of` for both, and so does the merge.
    # With one, the two may have moved apart.
    if own and [(m["sha256_out"], a) for m, a in changes] != [(done[of]["sha256_out"], 1.0)]:
        return None
    return {"kind": "copy", "of": of, "sha256_out": done[of]["sha256_out"],
            "shape": done[of].get("shape") or parent.tensors[of]["shape"]}


def _exact(view, name) -> np.ndarray:
    """The tensor in fp32, without the fp16 rounding of tensor_f32: a merge then starts on
    whole steps of the grid. Matrix shape (SPEC §3.1) unless it is raw."""
    e = view.tensors[name]
    if e["kind"] == "raw":
        return view.tensor_f32(name).astype(np.float32)
    q, s = (view.q8g if e["kind"] == "q8g" else view.q4g)(name)
    m = Q.mat(e["shape"])
    q, w = q.reshape(m), np.empty(m, np.float32)
    more = view.delta_f32(name).reshape(m) if e["kind"].startswith("q4g+") else None

    def one(p):
        x = q[p].reshape(-1, s.shape[1], m[1] // s.shape[1]) * s[p].astype(np.float32)[..., None]
        w[p] = x.reshape(w[p].shape)
        if more is not None:
            w[p] += more[p]

    each(one, Q.pieces(m))
    return w


def _merge_tensor(name, parent, views, strengths, g, entries, codec, lost) -> dict:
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
    if len(changed) == 1 and strengths[changed[0]] == 1.0 and kinds[changed[0]] != "copy":
        return _copy_entry(name, views[changed[0]], entries)
    shapes = {tuple(views[i].tensors[name]["shape"]) for i in changed}
    if pe is None or shapes != {tuple(pe["shape"])}:
        if len(changed) > 1:
            raise ValueError(f"{name}: one delta adds or resizes this tensor and another "
                             "changes it too")
        raise ValueError(f"{name}: a new or resized tensor can't take strength "
                         f"{strengths[changed[0]]:g}; give that delta strength 1")
    layers = all(kinds[i] in _LAYERS for i in changed)
    # A low-rank change touches every weight by a little, which 4-bit codes can only hold on
    # average. New codes alone stay codes, so that the result is a plain 4-bit model.
    if pe["kind"].startswith("q4g") and any(kinds[i] in (*_LAYERS, *X.INDEXED) for i in changed):
        full = len(P.layers_of(pe)) >= P.MAX_LAYERS
        if layers and full:
            raise ValueError(f"{name}: parent already has {P.MAX_LAYERS} layers")
        entry = None if full else _add_layers(name, parent, views, strengths, changed, kinds, entries)
        if entry is not None:
            return entry
    # blend in fp32: W = P + Σ αᵢ (Aᵢ − P)
    at("blending", 0.3)
    w = _exact(parent, name).reshape(Q.mat(pe["shape"]))
    parts = [_exact(views[i], name).reshape(w.shape) for i in changed]

    def blend(r):
        for i, part in zip(changed, parts):
            part[r] -= w[r]
            part[r] *= np.float32(strengths[i])
        for part in parts:
            w[r] += part[r]

    each(blend, Q.pieces(w.shape))
    if pe["kind"] == "q8g":
        qB, sB = parent.q8g(name)
        streams = Q.grid8_encode(qB, sB, w, codec=codec, share=True)
        q, s = Q.grid8_apply(qB, sB, streams)
        for k, b in streams.items():
            entries[f"{name}::{k}"] = P._u8(b)
        return {"kind": "grid8", "shape": list(pe["shape"]), "payload_sha256": P._stream_hash(streams),
                "sha256_out": Q.digest_q8g(pe["shape"], q, s)}
    if (pe["kind"].startswith("q4g") and g % Q.Q8_GROUP == 0
            and any(views[i].tensors[name]["kind"] == "q8g" for i in changed)):
        # One of them is on a finer grid (auto-v3), and so is the sum: on the finest of theirs, or
        # on the finest there is if they have others.
        q, s = parent.q4g(name)
        same = all(kinds[i] == fine.KIND and strengths[i] == 1.0 for i in changed)
        grid = max(int(views[i].dtensors[name]["grid"]) for i in changed) if same else fine.TIMES[-1]
        j, grid = fine.exact(w, q, s, g, grid)
        streams, more = fine.pack(j, codec)
        for k, b in streams.items():
            entries[f"{name}::{k}"] = P._u8(b)
        e = {"kind": fine.KIND, "shape": list(pe["shape"]), "grid": grid, **more,
             "streams": sorted(streams), "payload_sha256": P._stream_hash(streams)}
        e["sha256_out"] = Q.digest_q8g(pe["shape"], *fine.decode(q, s, g, False, e, streams))
        return e
    if pe["kind"].startswith("q4g"):
        qB, sB = parent.q4g(name)
        plan = Q.grid_plan(sB, w, g, qB=qB)
        own = np.zeros(sB.shape, bool)
        for i in changed:
            own |= (views[i].q4g(name)[1] != sB if views[i].tensors[name]["kind"] != "raw" else True)
        streams = Q.grid_encode(qB, sB, w, g, codec=codec, plan=plan,
                                qF=Q.merged_codes(w, parts, sB, plan, own, g))
        q, s = Q.grid_apply(qB, sB, streams, g)
        got = Q.dequant(q, s, g)

        def kept(r):
            error = got[r].astype(np.float32) - w[r]
            return [((error * t[r]).sum(dtype=np.float64), np.square(t[r]).sum(dtype=np.float64))
                    for t in parts]

        found = np.array(each(kept, Q.pieces(w.shape))).sum(axis=0)
        if any(off < -0.5 * size for off, size in found):
            lost.append(name)
        for k, b in streams.items():
            entries[f"{name}::{k}"] = P._u8(b)
        return {"kind": "grid4", "shape": list(pe["shape"]), "payload_sha256": P._stream_hash(streams),
                "sha256_out": Q.digest_q4g(pe["shape"], q, s, g)}
    if pe["dtype"] not in st.FLOAT_DTYPES:
        raise ValueError(f"{name}: more than one delta changes this non-float tensor")
    out = P._raw_entry(name, pe["dtype"], pe["shape"], _to_dtype(w.reshape(pe["shape"]), pe["dtype"]),
                       entries)
    out["sha256_out"] = out.pop("sha256")
    return out


def _merge_files(parent, views, entries):
    """Model files: a file changed by one delta comes from it; changed by several,
    the last one's version wins (returned as notes)."""
    names = set(getattr(parent, "files", {})).union(*(v.files for v in views))
    out, new, notes = {}, {}, []
    pf = getattr(parent, "files", {})
    for fname in sorted(names):
        versions = [(i, v.files.get(fname)) for i, v in enumerate(views)
                    if v.files.get(fname) != pf.get(fname)]
        if not versions:
            out[fname] = pf[fname]
            continue
        if len({h for _, h in versions}) > 1:
            notes.append(fname)
        i, h = versions[-1]
        if h is not None:
            out[fname], new[fname] = h, views[i].file_bytes(fname)
    files_meta, files = P.delta_files(parent, out, new, entries.move)
    for key, data in files.items():
        entries[key] = P._u8(data)
    return files_meta, notes
