"""Base packs (.mbp), delta packs (.mdp), apply and verify (SPEC §4)."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time

import numpy as np

from . import files as F
from . import fine
from . import gpu
from . import methods as M
from . import quant as Q
from . import patches as X
from . import st
from .status import Track
from .work import at, in_order

MBP, MDP = "MBP1", "MDP1"


class IntegrityError(Exception):
    pass


class SourceMismatch(IntegrityError):
    """The original weights given for a delta are not the ones its parent was made from."""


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
            st.abort_open(out)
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
    codes, scales = Q.pack_nibbles(q), np.ascontiguousarray(s, "<f2").tobytes()
    entries[f"{name}::codes"] = _u8(codes)
    entries[f"{name}::scales"] = _u8(scales)
    return {"kind": "q4g", "shape": list(shape),
            "sha256": Q.digest_packed_q4g(shape, codes, scales, group)}


def _q8g_entry(name, shape, q, s, entries):
    entries[f"{name}::codes8"] = _u8(st.bytes_of(np.ascontiguousarray(q, np.int8)))
    entries[f"{name}::scales"] = _u8(np.ascontiguousarray(s, "<f2").tobytes())
    return {"kind": "q8g", "shape": list(shape), "sha256": Q.digest_q8g(shape, q, s)}


def output_names(names, files: dict | None = None) -> set:
    """The output layer (SPEC §3.1): lm_head, or, for a causal LM that has none
    (tied weights), the input embedding it shares."""
    heads = {n for n in names if n.endswith(("lm_head.weight", "embed_out.weight"))}
    if heads:
        return heads
    try:
        cfg = json.loads((files or {}).get("config.json", b"{}"))
    except ValueError:
        cfg = {}
    if not any(str(a).endswith("ForCausalLM") for a in cfg.get("architectures") or []):
        return set()
    return {n for n in names if n.endswith(("embed_tokens.weight", "wte.weight",
                                            "word_embeddings.weight"))}


def copied_tables(ft, base) -> dict:
    """{output layer: table} for a fine-tune saved with both, equal, of a base that has one
    (tied weights) or has them equal too. Only when the base keeps that table at 8 bits,
    so sharing it costs the output layer no accuracy (SPEC §3.3)."""
    q8 = {n: e["sha256"] for n, e in base.tensors.items() if e["kind"] == "q8g" and n in ft}
    out = {}
    for name in sorted(output_names(ft)) if q8 else ():
        own = base.tensors.get(name)
        for table in sorted(q8):
            if table == name or table in out or (own and own["sha256"] != q8[table]):
                continue
            t, u = ft[name].get(name), ft[table].get(table)
            if (u.dtype, u.shape) == (t.dtype, t.shape) and all(
                    np.array_equal(u.array[p], t.array[p]) for p in Q.pieces(Q.mat(t.shape))):
                out[name] = table
                break
    return out


def uses_q8(view) -> bool:
    return any(e["kind"] == "q8g" for e in view.tensors.values())


def _raw_entry(name, dtype, shape, data, entries):
    entries[f"{name}::raw"] = _u8(data)
    return {"kind": "raw", "dtype": dtype, "shape": list(shape),
            "sha256": Q.digest_raw(dtype, shape, data)}


MAX_LAYERS = 8  # unmerged deltas stacked on one tensor (SPEC §4.3)


def _prefix(i: int) -> str:
    """Stream prefix of unmerged layer i in an .mbp: d, d1, d2, ..."""
    return "d" if i == 0 else f"d{i}"


def layers_of(entry: dict) -> list[dict]:
    """Unmerged layers of an .mbp tensor entry, bottom first: [{kind, delta_meta, streams}]."""
    k = entry["kind"]
    if k == "q4g+stack":
        return entry["layers"]
    if k.startswith("q4g+"):
        return [{"kind": k[4:], "delta_meta": entry["delta_meta"], "streams": entry["streams"]}]
    return []


def chain_digest(base_digest: str, layers) -> str:
    """Digest of base + unmerged layers [(kind, streams, meta)], applied in order.
    One layer gives exactly the v1 q4g+<method> digest."""
    d = base_digest
    for kind, streams, meta in layers:
        d = M.digest_unmerged(kind, d, streams, meta)
    return d


def _unmerged_entry(name, shape, q, s, group, layers, entries):
    """q4g base part + unmerged layers [(kind, streams, meta)] -> .mbp entry."""
    if not 1 <= len(layers) <= MAX_LAYERS:
        raise st.FormatError(f"tensor {name}: {len(layers)} unmerged layers (max {MAX_LAYERS})")
    e = _q4g_entry(name, shape, q, s, group, entries)
    bd = e["sha256"]
    for i, (kind, streams, meta) in enumerate(layers):
        if kind not in M.UNMERGED:
            raise st.FormatError(f"tensor {name}: unknown unmerged kind {kind}")
        for k, v in streams.items():
            entries[f"{name}::{_prefix(i)}::{k}"] = _u8(v)
    if len(layers) == 1:
        kind, streams, meta = layers[0]
        e.update({"kind": "q4g+" + kind, "delta_meta": meta, "streams": sorted(streams)})
    else:
        e.update({"kind": "q4g+stack",
                  "layers": [{"kind": k, "delta_meta": m, "streams": sorted(st_)}
                             for k, st_, m in layers]})
    e["base_sha256"] = bd
    e["sha256"] = chain_digest(bd, layers)
    return e


def _sum_layers(layers, shape) -> np.ndarray:
    """Σ Δ̂_i in fp32, in layer order (SPEC §3.4 materialization)."""
    tot = None
    for kind, streams, meta in layers:
        dh = M.decode(kind, streams, Q.mat(shape), meta)
        tot = dh if tot is None else tot + dh
    return tot


def _put_files(files: dict, entries, say=lambda name: None) -> dict:
    """{name: bytes} -> entries + metadata {files, files_root}."""
    shas = {}
    for name in sorted(files):
        say(name)
        F.check_name(name)
        entries[F.PREFIX + name] = _u8(files[name])
        shas[name] = F.sha(files[name])
    return {"files": json.dumps(shas, sort_keys=True), "files_root": root_hash(shas)}


def delta_files(parent, out: dict, new: dict, say=lambda name: None) -> tuple[dict, dict]:
    """Model files of a delta. out: {name: sha256} of the resulting model, new: the bytes
    of (at least) the changed files, say(name): called before each one that takes time
    -> metadata {files, files_root_out}, entries."""
    old = getattr(parent, "files", {})
    meta, entries, patches = {}, {}, {}
    for name in sorted(set(old) | set(out)):
        F.check_name(name)
        if name not in out:
            meta[name] = {"kind": "deleted"}
        elif old.get(name) == out[name]:
            meta[name] = {"kind": "same", "sha256": out[name]}
        else:
            meta[name] = {"kind": "new", "sha256": out[name]}
            entries[F.PREFIX + name] = new[name]
    if sum(map(len, entries.values())) >= F.PATCH_SAVES:
        for key, data in entries.items():
            name = key[len(F.PREFIX):]
            say(name)
            before = parent.file_bytes(name) if name in old else b""
            if max(len(before), len(data)) > F.MAX_FILE:
                continue
            m, patch = F.make_patch(before, data)
            if len(patch) + 256 < len(data) and F.apply_patch(before, patch, m) == data:
                patches[key] = patch, {"kind": "patch", "sha256": out[name], **m,
                                       "payload_sha256": F.sha(patch),
                                       **({"from": old[name]} if name in old else {})}
    if sum(len(entries[k]) - len(p) for k, (p, _) in patches.items()) >= F.PATCH_SAVES:
        for key, (patch, m) in patches.items():
            entries[key], meta[key[len(F.PREFIX):]] = patch, m
    return ({"files": json.dumps(meta, sort_keys=True), "files_root_out": root_hash(out)},
            entries)


def _source_digest(t):
    """Hash source values before quantization, without copying a large tensor."""
    return Q.digest_raw(t.dtype, t.shape, memoryview(t.array.reshape(-1)).cast("B"))


def _model_info(model) -> dict:
    """Most common float dtype of the source weights (by element count)."""
    count = {}
    for name, sf in model.items():
        dt, shape, _, _ = sf.entries[name]
        if dt in st.FLOAT_DTYPES:
            count[dt] = count.get(dt, 0) + int(np.prod(shape))
    return {"source_dtype": max(count, key=count.get) if count else "F16"}


def _calib_info(hess, calib_path):
    if hess is None:
        return {}
    info = {"calibrated": True, "calibrated_tensors": len(hess)}
    if calib_path:
        from .tlm import file_sha256
        info["calibration_sha256"] = file_sha256(calib_path)
    return {"calibration": json.dumps(info)}


def weights(shape) -> int:
    return int(np.prod(shape, dtype=np.int64))


def _sizes(names, model=None, tensors=None) -> dict:
    """The work each tensor is: its weights, and a little for each."""
    out = {}
    for n in names:
        shape = model[n].entries[n][1] if model is not None and n in model else \
            (tensors or {}).get(n, {}).get("shape", ())
        out[n] = weights(shape) + 1000
    return out


def for_each(names, fn, write, progress=None, title: str = "", sizes: dict | None = None,
             cost: float = 8, then=lambda name, r: r) -> dict:
    """{name: fn(name, entries)}, several tensors at a time. What fn puts into `entries` goes
    into `write`, in the order of the names. cost: bytes that fn needs for each weight.
    then(name, what fn returned): makes the result of it, in this thread and in order."""
    names = list(names)
    sizes = sizes or dict.fromkeys(names, 1)
    track, out = Track(progress, title, {n: sizes[n] for n in names}), {}

    def one(name):
        new = {}
        with track.on(name):
            return name, fn(name, new), new

    def put(r):
        name, result, new = r
        out[name] = then(name, result)
        for k, v in new.items():
            write[k] = v

    in_order(one, names, put, cost=lambda n: int(cost * sizes[n]))
    return out


def _digests(model: dict, progress=None, title: str = "") -> dict:
    """The hash of every tensor of a model."""
    return for_each(sorted(model), lambda n, _: _source_digest(model[n].get(n)), {}, progress,
                    title, _sizes(model, model), cost=0)


@_cleanup_on_error
def pack_base(model_path: str, out_path: str, group: int = 32, source: str = "",
              hess: dict | None = None, calib_path: str | None = None, log=None,
              progress=None, output_bits: int = 8) -> dict:
    """hess: name -> XᵀX/N of the layer input; when given, codes are chosen by
    GPTQ on the q4g scale grid (calibrated base, same format).
    output_bits: 8 stores the output layer as q8g, 4 as q4g like the rest.
    progress(i, n, name) is called before each tensor."""
    if output_bits not in (4, 8):
        raise ValueError("output_bits must be 4 or 8")
    model = st.open_model(model_path)
    files = F.collect(model_path)
    out8 = output_names(model, files) if output_bits == 8 else set()
    out = st.Writer(out_path)
    source_digests = {}

    def one(name, entries):
        t = model[name].get(name)
        at("reading", 0.1)
        source_digests[name] = _source_digest(t)
        if name in out8 and Q.eligible(t.shape, t.dtype, Q.Q8_GROUP):
            return _q8g_entry(name, t.shape, *Q.quantize8(st.rows(t)), entries)
        if Q.eligible(t.shape, t.dtype, group):
            w = st.rows(t)
            q, s = Q.quantize(w, group)
            at("packing", 1)
            if hess is not None and name in hess:
                from .calib import gptq_codes
                q = gptq_codes(np.asarray(w), s, hess[name], group)
                if log:
                    log(f"gptq {name}")
            return _q4g_entry(name, t.shape, q, s, group, entries)
        return _raw_entry(name, t.dtype, t.shape, model[name].get_bytes(name), entries)

    sizes = _sizes(model, model)
    gpu.start(sum(sizes.values()), progress)
    meta_t = for_each(sorted(model), one, out, progress, "Making the 4-bit base pack", sizes, cost=3)
    out.saving(progress)
    meta = {"format": MBP, "quant": "q4g", "group_size": group, "source": source,
            "scale_rule": Q.SCALE_RULE,
            "source_weights_sha256": root_hash(source_digests),
            "tensors": json.dumps(meta_t, sort_keys=True),
            "root_sha256": root_hash({n: m["sha256"] for n, m in meta_t.items()}),
            "weights_name": F.weights_name(model_path), **_model_info(model),
            **_put_files(files, out, out.move),
            **_calib_info(hess, calib_path)}
    out.close(meta, progress)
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
        self.files = json.loads(m.get("files", "{}"))
        for name in self.files:
            F.check_name(name)

    def file_bytes(self, name) -> bytes:
        b = self.f.get_bytes(F.PREFIX + name)
        if F.sha(b) != self.files[name]:
            raise IntegrityError(f"file {name}: hash mismatch")
        return b

    def q4g(self, name):
        shape = Q.mat(self.tensors[name]["shape"])
        q = Q.unpack_nibbles(self.f.get_bytes(f"{name}::codes"), shape)
        s = np.frombuffer(self.f.get_bytes(f"{name}::scales"), "<f2").reshape(
            shape[0], shape[1] // self.group)
        return q, s

    def q8g(self, name):
        return Q.unpack_q8(self.f.get(f"{name}::codes8").array, self.f.get_bytes(f"{name}::scales"),
                           Q.mat(self.tensors[name]["shape"]))

    def raw(self, name) -> bytes:
        return self.f.get_bytes(f"{name}::raw")

    def layers(self, name) -> list[tuple]:
        """Unmerged layers of a tensor as [(kind, streams, delta_meta)], bottom first."""
        return [(L["kind"], {k: self.f.get_bytes(f"{name}::{_prefix(i)}::{k}") for k in L["streams"]},
                 L["delta_meta"]) for i, L in enumerate(layers_of(self.tensors[name]))]

    def delta_f32(self, name) -> np.ndarray:
        """Σ of the unmerged deltas of a q4g+… tensor (what adapter kernels add)."""
        return _sum_layers(self.layers(name), self.tensors[name]["shape"])

    def tensor_f16(self, name) -> np.ndarray:
        """Dequantized weights (q4g), materialized base+deltas, or the raw tensor."""
        m = self.tensors[name]
        if m["kind"] == "q4g":
            return Q.dequant(*self.q4g(name), self.group).reshape(m["shape"])
        if m["kind"] == "q8g":
            return Q.dequant(*self.q8g(name), Q.Q8_GROUP).reshape(m["shape"])
        if m["kind"].startswith("q4g+"):
            return M.materialize(*self.q4g(name), self.group,
                                 self.delta_f32(name)).reshape(m["shape"])
        arr = np.frombuffer(self.raw(name), st._NP[m["dtype"]]).reshape(m["shape"])
        return arr

    def tensor_f32(self, name) -> np.ndarray:
        m = self.tensors[name]
        return _as_f32(name, self.tensor_f16(name), m["dtype"] if m["kind"] == "raw" else None)

    def _packed_digest(self, name, m):
        codes = self.f.get_bytes(f"{name}::codes")
        scales = self.f.get_bytes(f"{name}::scales")
        rows, cols = Q.mat(m["shape"])
        if (self.group < 1 or cols % self.group or len(codes) != (rows * cols + 1) // 2
                or len(scales) != 2 * rows * (cols // self.group)):
            raise st.FormatError(f"tensor {name}: invalid packed Q4 layout")
        return Q.digest_packed_q4g(m["shape"], codes, scales, self.group)

    def digest(self, name) -> str:
        m = self.tensors[name]
        if m["kind"] == "q4g":
            return self._packed_digest(name, m)
        if m["kind"] == "q8g":
            return Q.digest_q8g(m["shape"], *self.q8g(name))
        if m["kind"].startswith("q4g+"):
            bd = self._packed_digest(name, m)
            if bd != m["base_sha256"]:
                raise IntegrityError(f"tensor {name}: base part hash mismatch")
            layers = self.layers(name)
            if not 1 <= len(layers) <= MAX_LAYERS:
                raise st.FormatError(f"tensor {name}: bad unmerged layer count")
            for kind, streams, meta in layers:
                shape = Q.mat(m["shape"])
                if kind in ("lowrank", "lowrank+sparse"):
                    M.validate_lowrank(streams, shape, meta)
                if kind in X.RESIDUAL:
                    X.residual_parts(streams, shape, meta)
                elif kind == "sign1":
                    M.sign1_indices(streams, shape, meta)
                elif kind != "lowrank":
                    raise st.FormatError(f"tensor {name}: unknown layer {kind}")
            return chain_digest(bd, layers)
        if m["kind"] == "raw":
            return Q.digest_raw(m["dtype"], m["shape"], self.raw(name))
        raise st.FormatError(f"tensor {name}: unknown kind {m['kind']}")

    @_malformed
    def verify(self, progress=None) -> None:
        def one(name, _):
            d = self.digest(name)
            if d != self.tensors[name]["sha256"]:
                raise IntegrityError(f"tensor {name}: hash mismatch")
            return d

        if root_hash(_checked(self, one, progress)) != self.root:
            raise IntegrityError("root hash mismatch")
        for name in self.files:
            self.file_bytes(name)
        if "files_root" in self.meta and root_hash(self.files) != self.meta["files_root"]:
            raise IntegrityError("files root hash mismatch")


def _checked(view, fn, progress) -> dict:
    return for_each(view.tensors, fn, {}, progress, "Checking every tensor",
                    _sizes(view.tensors, tensors=view.tensors), cost=4)


def _label(view) -> str:
    m = getattr(view, "meta", {})
    return m.get("target_id") or m.get("source") or "this base pack"


def open_chain(base, *deltas):
    """base.mbp (path or view) + deltas applied in order, as a lazy view (no files written)."""
    v = base if not isinstance(base, str) else Pack(base)
    for d in deltas:
        v = Applied(v, d)
    return v


# --------------------------------------------------------------- delta pack

def check_source(base, bw, path, progress=None) -> None:
    """Are these the weights that the pack was made from?"""
    expected = base.meta.get("source_weights_sha256")
    if bw and expected:
        found = root_hash(_digests(bw, progress, "Checking the original weights"))
        if found != expected:
            raise SourceMismatch(f"{path}: not the weights the pack this delta goes "
                                 "on was made from; pass those with --base-weights, or use "
                                 "--method grid4 (which needs no original weights)")


@_cleanup_on_error
def pack_delta(base_pack: str, finetune_path: str, out_path: str,
               target_id: str = "", parent_id: str = "", method: str | None = None,
               base_weights: str | None = None, opt: M.Options | None = None,
               log=None, hess: dict | None = None, calib_path: str | None = None,
               progress=None, *, target_size=None, max_kl=None, optimize=None,
               max_error=None, eval_text=None, finer=None) -> dict:
    """method: auto-v2 or a forced codec, or legacy grid4 | lowrank | sign1 | auto (SPEC §3.4),
    or auto-v3, which runs the fine-tune (SPEC §12).
    lowrank/sign1/auto need base_weights (the original, unquantized base).
    hess: name -> XᵀX/N of the fine-tune's layer inputs (from `deltapack calibrate`);
    when given every method minimizes output error instead of weight error.
    finer: the plan of auto-v3 (autov3.Plan), which calls this to write the pack."""
    if method == M.V4 and finer is None:
        for given, x in (("--optimize", optimize), ("--max-error", max_error), ("--calib", hess)):
            if x is not None:
                raise ValueError(f"{given} doesn't go with --method auto-v4")
        from .autov4 import build
        return build(base_pack, finetune_path, out_path, target_id, parent_id, base_weights,
                     opt or M.Options(), log, progress, target_size, max_kl, eval_text)
    if method == M.MEASURED and finer is None:
        for given, x in (("--optimize", optimize), ("--max-error", max_error), ("--calib", hess)):
            if x is not None:
                raise ValueError(f"{given} doesn't go with --method auto-v3")
        from .autov3 import build
        return build(base_pack, finetune_path, out_path, target_id, parent_id, base_weights,
                     opt or M.Options(), log, progress, target_size, max_kl, eval_text)
    if finer is None and (method in M.ADVANCED or any(x is not None for x in
                                   (target_size, max_kl, optimize, max_error, eval_text))):
        from .adaptive import build
        return build(base_pack, finetune_path, out_path, target_id, parent_id, method or "auto-v2",
                     base_weights, opt or M.Options(), log, progress, hess, calib_path,
                     target_size, max_kl, optimize, max_error, eval_text)
    if method is None:
        method = "grid4"
    asked = method
    if finer is not None:                            # what isn't in the plan: as auto does it
        method = "auto" if base_weights else "grid4"
    if method not in M.METHODS:
        raise ValueError(f"unknown method {method}; choose from {M.METHODS}")
    if method != "grid4" and not base_weights:
        raise ValueError(f"method {method} needs the original base weights (--base-weights)")
    opt = opt or M.Options()
    base = Pack(base_pack) if isinstance(base_pack, str) else base_pack
    g = base.group
    ft = st.open_model(finetune_path)
    bw = st.open_model(base_weights) if base_weights else None
    if finer is None:                                # else it is done
        check_source(base, bw, base_weights, progress)
    source_digests = {}
    out, counts = st.Writer(out_path), {}
    names = sorted(set(ft) | set(base.tensors))
    ft_out8 = output_names(ft, F.collect(finetune_path)) if uses_q8(base) else set()
    copies = copied_tables(ft, base)

    def put(entries, name, streams, prefix=""):
        for k, v in streams.items():
            entries[f"{name}::{prefix}{k}"] = _u8(v)

    def one(name, entries) -> dict:
        """The entry of one tensor. What it takes in memory is gone when it returns."""
        if name not in ft:
            return {"kind": "deleted"}
        at("reading", 0.05)
        t = ft[name].get(name)
        source_digests[name] = _source_digest(t)
        bm = base.tensors.get(name)
        same_shape = bm is not None and tuple(bm["shape"]) == t.shape
        if finer is not None and name in finer:      # also one that didn't change (strict KL)
            return finely(name, t, bm, entries)
        if (bw is not None and same_shape and name in bw
                and bw[name].entries[name][0] == t.dtype
                and st.same_bytes(bw[name].get(name), t)):
            return {"kind": "same", "sha256_out": bm["sha256"]}
        if name in copies:                           # its hash is known after the loop
            return {"kind": "copy", "of": copies[name], "shape": list(t.shape)}
        if same_shape and bm["kind"] == "q8g" and t.dtype in st.FLOAT_DTYPES:
            # the 8-bit output layer: coded on the base's q8g grid, whatever the method
            qB, sB = base.q8g(name)
            streams = Q.grid8_encode(qB, sB, st.rows(t), codec=opt.codec)
            at("checking", 1)
            q, s = Q.grid8_apply(qB, sB, streams)  # encoder self-check
            put(entries, name, streams)
            return {"kind": "grid8", "shape": list(t.shape),
                    "payload_sha256": _stream_hash(streams),
                    "sha256_out": Q.digest_q8g(t.shape, q, s)}
        if same_shape and bm["kind"].startswith("q4g") and t.dtype in st.FLOAT_DTYPES:
            # parent is q4g, or q4g + unmerged layers (a chain): grid4 re-codes on the
            # parent's base grid (flattening its layers); lowrank/sign1 push a layer
            return changed(name, t, bm, entries)
        if bm and bm["kind"] == "raw" and bm["dtype"] == t.dtype \
                and same_shape and base.raw(name) == ft[name].get_bytes(name):
            return {"kind": "same", "sha256_out": bm["sha256"]}
        want8 = (bm is not None and bm["kind"] == "q8g") or name in ft_out8
        if want8 and Q.eligible(t.shape, t.dtype, Q.Q8_GROUP):  # e.g. a grown vocab
            e = _q8g_entry(name, t.shape, *Q.quantize8(st.rows(t)), entries)
        elif Q.eligible(t.shape, t.dtype, g):  # new or reshaped 2-D tensor
            e = _q4g_entry(name, t.shape, *Q.quantize(st.rows(t), g), g, entries)
        else:
            e = _raw_entry(name, t.dtype, t.shape, ft[name].get_bytes(name), entries)
        e["sha256_out"] = e.pop("sha256")
        return e

    def finely(name, t, bm, entries) -> dict:
        """The entry of a tensor that auto-v3 puts on a finer grid."""
        eight = bm["kind"] == "q8g"
        q, s = (base.q8g if eight else base.q4g)(name)
        j, grid = finer.encode(name, st.rows(t), q, s, Q.Q8_GROUP if eight else g, eight)
        if not j.any() and bm["kind"] in ("q4g", "q8g"):
            return {"kind": "same", "sha256_out": bm["sha256"]}
        streams, more = fine.pack(j, opt.codec)
        del j
        at("checking", 1)
        e = {"kind": fine.KIND, "shape": list(t.shape), "grid": grid, **more,
             "streams": sorted(streams), "payload_sha256": _stream_hash(streams)}
        e["sha256_out"] = Q.digest_q8g(t.shape, *fine.decode(q, s, g, eight, e, streams))
        put(entries, name, streams)
        return e

    def changed(name, t, bm, entries) -> dict:
        """The entry of a tensor that has 4-bit codes in the base."""
        f32, H = st.rows(t), (hess or {}).get(name)
        b32 = None
        if bw is not None and name in bw and tuple(bw[name].entries[name][1]) == t.shape:
            b32 = st.rows(bw[name].get(name))
        kind, plan = method, None
        if method != "grid4":
            if b32 is None:
                raise ValueError(f"{name}: missing or reshaped in --base-weights")
            at("looking for a small change", 0.2)
            d = st.Rows(f32.shape, lambda p: f32[p] - b32[p])
            if method == "auto":
                kind, plan = M.auto_choice(d, opt, H)
        if kind == "grid4":
            plan = None
            qB, sB = base.q4g(name)
            if H is not None:
                from .calib import gptq_codes
                w = np.asarray(f32)
                plan = Q.grid_plan(sB, w, g, qB=qB)
                streams = Q.grid_encode(qB, sB, w, g, codec=opt.codec, plan=plan,
                                        qF=gptq_codes(w, plan[1], H, g))
            else:
                streams = Q.grid_encode(qB, sB, f32, g, codec=opt.codec,
                                        src=b32 if bm["kind"] == "q4g" else None)
            at("checking", 1)
            q, s = Q.grid_apply(qB, sB, streams, g)  # encoder self-check
            del qB, sB
            digest = Q.digest_q4g(t.shape, q, s, g)
            if digest == bm["sha256"]:               # codes and scales unchanged
                return {"kind": "same", "sha256_out": digest}
            put(entries, name, streams)
            return {"kind": "grid4", "shape": list(t.shape),
                    "payload_sha256": _stream_hash(streams), "sha256_out": digest}
        d_fit = (np.asarray(f32) - base.tensor_f16(name).astype(np.float32).reshape(f32.shape)
                 if opt.absorb else None)
        if plan is not None:
            kind, streams, dmeta = M.encode_auto(d, opt, plan, H=H, d_fit=d_fit)
        else:
            kind, streams, dmeta = M.encode(method, d, opt, H=H, d_fit=d_fit)
        put(entries, name, streams, "d::")
        return {"kind": kind, "shape": list(t.shape), "delta_meta": dmeta,
                "streams": sorted(streams), "payload_sha256": _stream_hash(streams),
                "sha256_out": M.digest_unmerged(kind, bm["sha256"], streams, dmeta)}

    sizes = _sizes(names, ft, base.tensors)
    gpu.start(sum(sizes.values()), progress)
    meta_t = for_each(names, one, out, progress, "Comparing and compressing", sizes)
    for name, m in meta_t.items():
        if m["kind"] == "deleted":
            continue
        counts[m["kind"]] = counts.get(m["kind"], 0) + 1
        if log:
            log(f"{name:60s} {m['kind']}" + (f" rank={m['delta_meta']['rank']}"
                                             if m["kind"] == "lowrank" else ""))
    for m in meta_t.values():
        if m["kind"] == "copy":
            m["sha256_out"] = meta_t[m["of"]]["sha256_out"]
    out_digests = {n: m["sha256_out"] for n, m in meta_t.items() if m["kind"] != "deleted"}
    out.saving(progress)
    ft_files = F.collect(finetune_path)
    files_meta, files = delta_files(base, {n: F.sha(b) for n, b in ft_files.items()}, ft_files,
                                    out.move)
    for key, data in files.items():
        out[key] = _u8(data)
    for name, m in meta_t.items():
        if m["kind"] in M.UNMERGED and len(layers_of(base.tensors[name])) >= MAX_LAYERS:
            raise ValueError(f"{name}: parent already has {MAX_LAYERS} unmerged layers; "
                             "use --method grid4 to flatten the stack")
    meta = {"format": MDP, "base_root_sha256": base.root, "group_size": g,
            "target_id": target_id, "parent_id": parent_id, "method": asked,
            "options": json.dumps(vars(opt)), "kinds": json.dumps(counts),
            **(finer.info if finer is not None else {}),
            **_calib_info(hess, calib_path),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tensors": json.dumps(meta_t, sort_keys=True),
            "root_sha256_out": root_hash(out_digests),
            **files_meta,
            "source_weights_sha256": root_hash(source_digests),
            "weights_name": F.weights_name(finetune_path), **_model_info(ft)}
    out.close(meta, progress)
    return meta


@_cleanup_on_error
@_malformed
def apply_delta(base_pack, delta_pack: str, out_path: str, progress=None) -> dict:
    """base.mbp (path or view, e.g. open_chain(...)) + ft.mdp -> ft.mbp.
    Every tensor is verified before publish."""
    return write_view(Applied(base_pack, delta_pack), out_path, progress)


def write_view(v, out_path: str, progress=None) -> dict:
    """Write a pack view (Pack or Applied) as an .mbp, checking every tensor hash."""
    g, out = v.group, st.Writer(out_path)

    def one(name, entries):
        tm = v.tensors[name]
        if tm["kind"] == "q4g":
            e = _q4g_entry(name, tm["shape"], *v.q4g(name), g, entries)
        elif tm["kind"] == "q8g":
            e = _q8g_entry(name, tm["shape"], *v.q8g(name), entries)
        elif tm["kind"].startswith("q4g+"):
            e = _unmerged_entry(name, tm["shape"], *v.q4g(name), g, v.layers(name), entries)
        elif tm["kind"] == "raw":
            e = _raw_entry(name, tm["dtype"], tm["shape"], v.raw(name), entries)
        else:
            raise st.FormatError(f"tensor {name}: unknown kind {tm['kind']}")
        if e["sha256"] != tm["sha256"]:
            raise IntegrityError(f"tensor {name}: output hash mismatch")
        return e

    try:
        out_t = for_each(sorted(v.tensors), one, out, progress, "Writing the 4-bit model",
                         _sizes(v.tensors, tensors=v.tensors), cost=5)
        root = root_hash({n: e["sha256"] for n, e in out_t.items()})
        if root != v.root:
            raise IntegrityError("output root hash mismatch")
        out.saving(progress)
        files = {n: v.file_bytes(n) for n in v.files}
        fmeta = _put_files(files, out, out.move)
        want = v.meta.get("files_root_out", v.meta.get("files_root"))
        if want is not None and fmeta["files_root"] != want:
            raise IntegrityError("files root hash mismatch")
        meta = {"format": MBP, "quant": "q4g", "group_size": g,
                "source": v.meta.get("target_id", v.meta.get("source", "")),
                "tensors": json.dumps(out_t, sort_keys=True), "root_sha256": root, **fmeta,
                **{k: v.meta[k] for k in ("weights_name", "source_dtype", "source_weights_sha256")
                   if k in v.meta}}
        out.close(meta, progress)
    except BaseException:
        out.abort()
        raise
    return meta


def export(v, out_path: str, progress=None) -> None:
    """Write a pack view as one fp16 .safetensors file (deltas added in)."""
    out = st.Writer(out_path)

    def one(name, new):
        tm = v.tensors[name]
        new[name] = ((tm["dtype"], tuple(tm["shape"]), v.raw(name)) if tm["kind"] == "raw"
                     else v.tensor_f16(name))

    try:
        for_each(sorted(v.tensors), one, out, progress, "Writing the weights",
                 _sizes(v.tensors, tensors=v.tensors), cost=8)
        out.close(progress=progress)
    except BaseException:
        out.abort()
        raise


def _check_copy(name, tensors: dict) -> str:
    """The table a `copy` entry of a delta repeats; refuses one that can't be resolved."""
    m = tensors[name]
    of = m["of"]
    if not isinstance(of, str) or tensors.get(of, {"kind": "deleted"})["kind"] in ("copy", "deleted"):
        raise st.FormatError(f"tensor {name}: copy of {of!r}, which this delta doesn't store")
    if m["sha256_out"] != tensors[of]["sha256_out"]:
        raise IntegrityError(f"tensor {name}: not the hash of {of}, which it copies")
    if "shape" in tensors[of] and m["shape"] != tensors[of]["shape"]:
        raise st.FormatError(f"tensor {name}: not the shape of {of}, which it copies")
    return of


_GRID4_KEYS = ("mask", "vals", "esc_idx", "esc_scale", "esc_codes")


class Applied:
    """A virtual .mbp: parent (Pack or another Applied) + one .mdp, read one tensor
    at a time, without writing the applied pack. Chains: open_chain(base, d1, d2).

    `tensors` holds the .mbp entries the applied pack would have (from metadata
    only). Each tensor is checked against the delta's sha256_out when its data is
    first read; `verify()` reads all and checks the root."""

    @_malformed
    def __init__(self, parent, delta_pack: str):
        self.parent = Pack(parent) if isinstance(parent, str) else parent
        self.d = st.SafeFile(delta_pack)
        m = self.d.metadata
        if m.get("format") != MDP:
            raise st.FormatError(f"{delta_pack}: not an {MDP} pack")
        if m["base_root_sha256"] != self.parent.root:
            want = m.get("parent_id") or m["base_root_sha256"][:16]
            raise IntegrityError(
                f"{os.path.basename(delta_pack)} was made for a different base: it needs "
                f"{want} (root {m['base_root_sha256'][:12]}…), but it was given "
                f"{_label(self.parent)} (root {self.parent.root[:12]}…). For a chain, give the "
                "deltas in the order they were made.")
        self.group = self.parent.group
        if int(m["group_size"]) != self.group:
            raise IntegrityError("group size mismatch")
        self.meta = m
        self.root = m["root_sha256_out"]
        self.dtensors = json.loads(m["tensors"])
        self.tensors = {}
        for name, tm in sorted(self.dtensors.items(), key=lambda x: x[1]["kind"] == "copy"):
            if tm["kind"] != "deleted":
                self.tensors[name] = self._entry(name, tm)
        self._last = threading.local()      # each thread's last tensor: they are used in turn
        self.dfiles = json.loads(m.get("files", "{}"))
        self.files = dict(getattr(self.parent, "files", {}))
        for name, fm in self.dfiles.items():
            F.check_name(name)
            if fm["kind"] == "deleted":
                self.files.pop(name, None)
            elif fm["kind"] == "same":
                if self.files.get(name) != fm["sha256"]:
                    raise IntegrityError(f"file {name}: parent has a different version")
            elif fm["kind"] == "patch":
                if "from" in fm and self.files.get(name) != fm["from"]:
                    raise IntegrityError(f"file {name}: parent has a different version")
                self.files[name] = fm["sha256"]
            elif fm["kind"] == "new":
                self.files[name] = fm["sha256"]
            else:
                raise st.FormatError(f"file {name}: unknown kind {fm['kind']}")

    @_malformed
    def file_bytes(self, name) -> bytes:
        fm = self.dfiles.get(name)
        if fm is None or fm["kind"] == "same":
            return self.parent.file_bytes(name)
        b = self.d.get_bytes(F.PREFIX + name)
        if fm["kind"] == "patch":
            b = F.apply_patch(self.parent.file_bytes(name) if "from" in fm else b"", b, fm)
        if F.sha(b) != self.files[name]:
            raise IntegrityError(f"file {name}: hash mismatch")
        return b

    def _entry(self, name, tm) -> dict:
        kind = tm["kind"]
        if kind == "same":
            return dict(self.parent.tensors[name])
        if kind == "copy":
            e = dict(self.tensors[_check_copy(name, self.dtensors)])
            if e["kind"] not in ("q8g", "raw") or e["shape"] != tm["shape"]:
                raise st.FormatError(f"tensor {name}: can't be a copy of {tm['of']} ({e['kind']})")
            return e
        if kind in X.INDEXED:
            return {"kind": f"q{int(tm['bits'])}g", "shape": tm["shape"], "sha256": tm["sha256_out"]}
        if kind in ("grid4", "q4g"):
            return {"kind": "q4g", "shape": tm["shape"], "sha256": tm["sha256_out"]}
        if kind == fine.KIND:
            pe = self.parent.tensors.get(name)
            if pe is None or pe["kind"] == "raw" or pe["shape"] != tm["shape"]:
                raise st.FormatError(f"tensor {name}: finer codes need a parent of the same shape")
        if kind in ("grid8", "q8g", fine.KIND):
            return {"kind": "q8g", "shape": tm["shape"], "sha256": tm["sha256_out"]}
        if kind == "raw":
            return {"kind": "raw", "dtype": tm["dtype"], "shape": tm["shape"],
                    "sha256": tm["sha256_out"]}
        if kind in M.UNMERGED:
            pe = self.parent.tensors[name]
            if not pe["kind"].startswith("q4g"):
                raise st.FormatError(f"tensor {name}: unmerged delta on a {pe['kind']} tensor")
            if tm["shape"] != pe["shape"]:
                raise st.FormatError(f"tensor {name}: adapter cannot resize its parent")
            below = layers_of(pe)
            if len(below) + 1 > MAX_LAYERS:
                raise st.FormatError(f"tensor {name}: more than {MAX_LAYERS} unmerged layers")
            new = {"kind": kind, "delta_meta": tm["delta_meta"], "streams": tm["streams"]}
            e = {"shape": tm["shape"], "sha256": tm["sha256_out"],
                 "base_sha256": pe.get("base_sha256", pe["sha256"])}
            if not below:
                e.update({"kind": "q4g+" + kind, "delta_meta": tm["delta_meta"],
                          "streams": tm["streams"]})
            else:
                e.update({"kind": "q4g+stack", "layers": below + [new]})
            return e
        raise st.FormatError(f"tensor {name}: unknown kind {kind}")

    def _resolve(self, name):
        """(q, s, layers) or raw bytes of one tensor, hash-checked; last one cached."""
        if getattr(self._last, "name", None) == name:
            return self._last.value
        tm, e, g, d = self.dtensors[name], self.tensors[name], self.group, self.d
        kind = tm["kind"]
        if kind == "same":
            p = self.parent
            res = ("raw", p.raw(name)) if e["kind"] == "raw" else \
                ("q8g", *p.q8g(name), []) if e["kind"] == "q8g" else \
                ("q4g", *p.q4g(name), p.layers(name) if e["kind"] != "q4g" else [])
        elif kind == "copy":
            res = self._resolve(tm["of"])
        elif kind in X.INDEXED:
            streams = {k: d.get_bytes(f"{name}::{k}") for k in tm["streams"]}
            if _stream_hash(streams) != tm["payload_sha256"]:
                raise IntegrityError(f"tensor {name}: payload hash mismatch")
            res = X.apply(self.parent, name, tm, streams)
        elif kind == "grid4":
            streams = {k: d.get_bytes(f"{name}::{k}") for k in _GRID4_KEYS}
            if _stream_hash(streams) != tm["payload_sha256"]:
                raise IntegrityError(f"tensor {name}: payload hash mismatch")
            res = ("q4g", *Q.grid_apply(*self.parent.q4g(name), streams, g), [])
        elif kind == "grid8":
            streams = {k: d.get_bytes(f"{name}::{k}") for k in Q.GRID8_KEYS}
            if _stream_hash(streams) != tm["payload_sha256"]:
                raise IntegrityError(f"tensor {name}: payload hash mismatch")
            res = ("q8g", *Q.grid8_apply(*self.parent.q8g(name), streams), [])
        elif kind == fine.KIND:
            streams = {k: d.get_bytes(f"{name}::{k}") for k in fine.KEYS}
            if _stream_hash(streams) != tm["payload_sha256"]:
                raise IntegrityError(f"tensor {name}: payload hash mismatch")
            eight = self.parent.tensors[name]["kind"] == "q8g"
            res = ("q8g", *fine.decode(*(self.parent.q8g if eight else self.parent.q4g)(name), g,
                                       eight, tm, streams), [])
        elif kind == "q8g":
            res = ("q8g", *Q.unpack_q8(d.get_bytes(f"{name}::codes8"),
                                       d.get_bytes(f"{name}::scales"), Q.mat(tm["shape"])), [])
        elif kind == "q4g":
            shape = Q.mat(tm["shape"])
            q = Q.unpack_nibbles(d.get_bytes(f"{name}::codes"), shape)
            s = np.frombuffer(d.get_bytes(f"{name}::scales"), "<f2").reshape(
                shape[0], shape[1] // g)
            res = ("q4g", q, s, [])
        elif kind == "raw":
            res = ("raw", d.get_bytes(f"{name}::raw"))
        else:  # unmerged: push one layer onto the parent's
            streams = {k: d.get_bytes(f"{name}::d::{k}") for k in tm["streams"]}
            if _stream_hash(streams) != tm["payload_sha256"]:
                raise IntegrityError(f"tensor {name}: payload hash mismatch")
            if kind in ("lowrank", "lowrank+sparse"):
                M.validate_lowrank(streams, Q.mat(tm["shape"]), tm["delta_meta"])
            if kind in X.RESIDUAL:
                X.residual_parts(streams, Q.mat(tm["shape"]), tm["delta_meta"])
            elif kind != "lowrank":
                M.sign1_indices(streams, Q.mat(tm["shape"]), tm["delta_meta"])
            p = self.parent
            below = p.layers(name) if p.tensors[name]["kind"] != "q4g" else []
            res = ("q4g", *p.q4g(name), below + [(kind, streams, tm["delta_meta"])])
        # hash check against what the delta promised
        if res[0] == "raw":
            dg = Q.digest_raw(e["dtype"], e["shape"], res[1])
        elif res[0] == "q8g":
            dg = Q.digest_q8g(e["shape"], res[1], res[2])
        else:
            dg = Q.digest_q4g(e["shape"], res[1], res[2], g)
            if res[3]:
                dg = chain_digest(dg, res[3])
        if dg != e["sha256"]:
            raise IntegrityError(f"tensor {name}: output hash mismatch")
        self._last.name, self._last.value = name, res
        return res

    def q4g(self, name):
        r = self._resolve(name)
        if r[0] != "q4g":
            raise st.FormatError(f"tensor {name}: not q4g")
        return r[1], r[2]

    def q8g(self, name):
        r = self._resolve(name)
        if r[0] != "q8g":
            raise st.FormatError(f"tensor {name}: not q8g")
        return r[1], r[2]

    def raw(self, name) -> bytes:
        r = self._resolve(name)
        if r[0] != "raw":
            raise st.FormatError(f"tensor {name}: not raw")
        return r[1]

    def layers(self, name):
        r = self._resolve(name)
        return r[3] if r[0] == "q4g" else []

    def delta_f32(self, name):
        return _sum_layers(self.layers(name), self.tensors[name]["shape"])

    def tensor_f16(self, name):
        e = self.tensors[name]
        r = self._resolve(name)
        if r[0] == "raw":
            return np.frombuffer(r[1], st._NP[e["dtype"]]).reshape(e["shape"])
        if r[0] == "q8g":
            return Q.dequant(r[1], r[2], Q.Q8_GROUP).reshape(e["shape"])
        if r[3]:
            return M.materialize(r[1], r[2], self.group,
                                 _sum_layers(r[3], e["shape"])).reshape(e["shape"])
        return Q.dequant(r[1], r[2], self.group).reshape(e["shape"])

    def tensor_f32(self, name):
        e = self.tensors[name]
        return _as_f32(name, self.tensor_f16(name), e["dtype"] if e["kind"] == "raw" else None)

    def digest(self, name):
        self._resolve(name)
        return self.tensors[name]["sha256"]

    @_malformed
    def verify(self, progress=None):
        if root_hash(_checked(self, lambda n, _: self.digest(n), progress)) != self.root:
            raise IntegrityError("output root hash mismatch")
        for name in self.files:
            self.file_bytes(name)
        if "files_root_out" in self.meta and root_hash(self.files) != self.meta["files_root_out"]:
            raise IntegrityError("files root hash mismatch")


@_malformed
def verify_delta(path: str, progress=None) -> dict:
    """Check a .mdp on its own: format, and every tensor's payload hash."""
    d = st.SafeFile(path)
    m = d.metadata
    if m.get("format") != MDP:
        raise st.FormatError(f"{path}: not an {MDP} pack")
    tmeta = json.loads(m["tensors"])

    def one(name, _):
        tm = tmeta[name]
        if tm["kind"] in ("grid4", "grid8", fine.KIND, *X.INDEXED, *M.UNMERGED):
            keys = tm.get("streams") or (list(Q.GRID8_KEYS) if tm["kind"] == "grid8" else
                                         ["mask", "vals", "esc_idx", "esc_scale", "esc_codes"])
            pre = f"{name}::d::" if tm["kind"] in M.UNMERGED else f"{name}::"
            data = {k: d.get_bytes(pre + k) for k in keys}
            if _stream_hash(data) != tm["payload_sha256"]:
                raise IntegrityError(f"tensor {name}: payload hash mismatch")
            if tm["kind"] == "sign1":
                M.sign1_indices(data, Q.mat(tm["shape"]), tm["delta_meta"])
            if tm["kind"] == fine.KIND:
                fine.unpack(data, tm["wide"], Q.mat(tm["shape"]))
            if tm["kind"] in X.INDEXED:
                X.parts(tm, data, int(m["group_size"]))
            if tm["kind"] in X.RESIDUAL:
                X.residual_parts(data, Q.mat(tm["shape"]), tm["delta_meta"])
            if tm["kind"] in ("lowrank", "lowrank+sparse"):
                M.validate_lowrank(data, Q.mat(tm["shape"]), tm["delta_meta"])
        elif tm["kind"] in ("raw", "q4g", "q8g"):
            # New and resized tensors carry their entire output in the delta.
            shape = tm["shape"]
            if tm["kind"] == "raw":
                digest = Q.digest_raw(tm["dtype"], shape, d.get_bytes(f"{name}::raw"))
            elif tm["kind"] == "q8g":
                q, s = Q.unpack_q8(d.get_bytes(f"{name}::codes8"),
                                   d.get_bytes(f"{name}::scales"), Q.mat(shape))
                digest = Q.digest_q8g(shape, q, s)
            else:
                group = int(m["group_size"])
                rows, cols = Q.mat(shape)
                codes = d.get_bytes(f"{name}::codes")
                if group < 1 or cols % group or len(codes) != (rows * cols + 1) // 2:
                    raise st.FormatError(f"tensor {name}: invalid q4g layout")
                q = Q.unpack_nibbles(codes, (rows, cols))
                s = np.frombuffer(d.get_bytes(f"{name}::scales"), "<f2").reshape(rows, cols // group)
                digest = Q.digest_q4g(shape, q, s, group)
            if digest != tm["sha256_out"]:
                raise IntegrityError(f"tensor {name}: output hash mismatch")
        elif tm["kind"] == "copy":
            _check_copy(name, tmeta)
        elif tm["kind"] not in ("same", "deleted"):
            raise st.FormatError(f"tensor {name}: unknown kind {tm['kind']}")

    for_each(tmeta, one, {}, progress, "Checking every tensor", _sizes(tmeta, tensors=tmeta), cost=4)
    for fname, fm in json.loads(m.get("files", "{}")).items():
        F.check_name(fname)
        if fm["kind"] in ("new", "patch") and F.sha(d.get_bytes(F.PREFIX + fname)) != fm[
                "sha256" if fm["kind"] == "new" else "payload_sha256"]:
            raise IntegrityError(f"file {fname}: hash mismatch")
    return {"tensors": len(tmeta), "base_root_sha256": m["base_root_sha256"]}
