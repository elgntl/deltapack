"""Write a pack view (base pack, or base + deltas) as a normal Hugging Face model
folder: sharded *.safetensors + index, plus the model files the pack carries
(config, tokenizer, chat template). Loads with transformers, vLLM, diffusers, etc.
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from . import pack as P
from . import st
from .work import at

DTYPES = {"auto": None, "fp16": "F16", "bf16": "BF16", "fp32": "F32"}
_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
          "U8": 1, "U16": 2, "U32": 4, "U64": 8, "BOOL": 1}
SHARD = 5 * 1000**3


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """Round to nearest even; returned as uint16 storage."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _out_dtype(entry: dict, want: str | None) -> str:
    src = entry["dtype"] if entry["kind"] == "raw" else "F16"
    if want is None or src not in st.FLOAT_DTYPES:
        return src
    return want


def _tensor(view, name, entry, dt) -> tuple:
    shape = tuple(entry["shape"])
    if entry["kind"] == "raw" and entry["dtype"] == dt:
        return dt, shape, view.raw(name)
    if entry["kind"] != "raw" and dt == "F16":
        return dt, shape, np.ascontiguousarray(view.tensor_f16(name), "<f2").tobytes()
    x = view.tensor_f32(name)
    if dt == "BF16":
        return dt, shape, f32_to_bf16(x).tobytes()
    return dt, shape, np.ascontiguousarray(x, {"F16": "<f2", "F32": "<f4", "F64": "<f8"}[dt]).tobytes()


class _Shards:
    """Writes each tensor to its file; the names come file by file."""

    def __init__(self, folder: str, where: dict):
        self.folder, self.where, self.name, self.w = folder, where, None, None

    def __setitem__(self, n, value):
        if self.where[n] != self.name:
            self.close()
            self.name = self.where[n]
            self.w = st.Writer(os.path.join(self.folder, self.name))
        self.w[n] = value

    def close(self):
        if self.w is not None:
            self.w.close({"format": "pt"})
            self.w = None

    def abort(self):
        if self.w is not None:
            self.w.abort()


def export_folder(view, out_dir: str, dtype: str = "auto", progress=None,
                  shard_bytes: int = SHARD) -> dict:
    """Write `view` to `out_dir` (must not exist or be empty). Every tensor is
    hash-checked on the way (the view's own checks). Returns a summary."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {sorted(DTYPES)}")
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise ValueError(f"{out_dir} already exists and is not empty; choose a new folder")
    want = DTYPES[dtype]
    stem = view.meta.get("weights_name", "model")
    names = sorted(view.tensors)
    plan, shards, cur, cur_size = {}, [], [], 0
    for n in names:
        e = view.tensors[n]
        dt = _out_dtype(e, want)
        nbytes = int(np.prod(e["shape"], dtype=np.int64)) * _BYTES[dt]
        if cur and cur_size + nbytes > shard_bytes:
            shards.append(cur)
            cur, cur_size = [], 0
        cur.append(n)
        cur_size += nbytes
        plan[n] = dt
    if cur:
        shards.append(cur)
    k = len(shards)
    fnames = ([f"{stem}.safetensors"] if k == 1 else
              [f"{stem}-{i + 1:05d}-of-{k:05d}.safetensors" for i in range(k)])

    tmp = out_dir.rstrip("/") + ".partial"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    weight_map = {n: fname for fname, members in zip(fnames, shards) for n in members}

    def one(n, new):
        if isinstance(view, P.Pack) and view.digest(n) != view.tensors[n]["sha256"]:
            raise P.IntegrityError(f"tensor {n}: hash mismatch")
        at("writing", 1)
        new[n] = _tensor(view, n, view.tensors[n], plan[n])
        return len(new[n][2])

    out = _Shards(tmp, weight_map)
    try:
        try:
            total = sum(P.for_each(names, one, out, progress, "Writing the model",
                                   P._sizes(names, tensors=view.tensors)).values())
            out.close()
        except BaseException:
            out.abort()
            raise
        if k > 1:
            with open(os.path.join(tmp, f"{stem}.safetensors.index.json"), "w") as f:
                json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f,
                          indent=2)
        for fname in getattr(view, "files", {}):
            with open(os.path.join(tmp, fname), "wb") as f:
                f.write(view.file_bytes(fname))
        if os.path.exists(out_dir):
            os.rmdir(out_dir)
        os.replace(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"tensors": len(names), "shards": k, "bytes": total,
            "files": sorted(getattr(view, "files", {}))}

