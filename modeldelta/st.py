"""Minimal safetensors reader/writer on NumPy, with bf16 support (no torch).

Layout: u64 little-endian header length | JSON header | byte buffer.
bf16 tensors are exposed as uint16 arrays tagged dtype "BF16"; use `to_f32`.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass

import numpy as np

MAX_HEADER = 100 * 1024 * 1024  # refuse absurd headers (hostile files)

_NP = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U8": np.uint8, "U16": np.uint16, "U32": np.uint32, "U64": np.uint64,
    "BOOL": np.bool_,
}
_FROM_NP = {np.dtype(v): k for k, v in _NP.items() if k != "BF16"}
FLOAT_DTYPES = {"F64", "F32", "F16", "BF16"}


class FormatError(ValueError):
    pass


@dataclass
class TensorRef:
    name: str
    dtype: str
    shape: tuple
    array: np.ndarray  # raw storage view (bf16 -> uint16)


def to_f32(t: TensorRef) -> np.ndarray:
    if t.dtype == "BF16":
        return (t.array.astype(np.uint32) << 16).view(np.float32)
    if t.dtype not in FLOAT_DTYPES:
        raise TypeError(f"{t.name}: not a float tensor ({t.dtype})")
    return t.array.astype(np.float32)


class SafeFile:
    """Read-only, memory-mapped safetensors file with bounds checks."""

    def __init__(self, path: str):
        self.path = path
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise FormatError("truncated header length")
            (n,) = struct.unpack("<Q", raw)
            if n > MAX_HEADER or 8 + n > size:
                raise FormatError("bad header length")
            try:
                header = json.loads(f.read(n))
            except json.JSONDecodeError as e:
                raise FormatError(f"bad header JSON: {e}") from None
        if not isinstance(header, dict):
            raise FormatError("header is not an object")
        self.metadata = header.pop("__metadata__", None) or {}
        self._base = 8 + n
        self._buf_len = size - self._base
        self._mm = np.memmap(path, dtype=np.uint8, mode="r") if size > 0 else None
        self.entries = {}
        for name, e in header.items():
            dt, shape, (a, b) = e["dtype"], tuple(e["shape"]), e["data_offsets"]
            if dt not in _NP:
                raise FormatError(f"{name}: unsupported dtype {dt}")
            if not (0 <= a <= b <= self._buf_len):
                raise FormatError(f"{name}: offsets out of range")
            count = int(np.prod(shape, dtype=np.int64)) if shape else 1
            if count * np.dtype(_NP[dt]).itemsize != b - a:
                raise FormatError(f"{name}: size does not match shape")
            self.entries[name] = (dt, shape, a, b)

    def names(self):
        return list(self.entries)

    def get(self, name: str) -> TensorRef:
        dt, shape, a, b = self.entries[name]
        view = self._mm[self._base + a: self._base + b].view(_NP[dt]).reshape(shape)
        return TensorRef(name, dt, shape, view)

    def get_bytes(self, name: str) -> bytes:
        dt, shape, a, b = self.entries[name]
        return bytes(self._mm[self._base + a: self._base + b])


def write(path: str, tensors: dict, metadata: dict | None = None):
    """tensors: name -> np.ndarray, or name -> (dtype_str, shape, bytes)."""
    header, chunks, off = {}, [], 0
    for name in sorted(tensors):
        v = tensors[name]
        if isinstance(v, tuple):
            dt, shape, data = v
        else:
            arr = np.ascontiguousarray(v)
            dt, shape, data = _FROM_NP[arr.dtype], arr.shape, arr.tobytes()
        header[name] = {"dtype": dt, "shape": list(shape),
                        "data_offsets": [off, off + len(data)]}
        chunks.append(data)
        off += len(data)
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)  # atomic publish


def open_model(path: str) -> dict:
    """A model = one .safetensors file or a directory of shards.
    Returns name -> (SafeFile, name)."""
    files = ([os.path.join(path, f) for f in sorted(os.listdir(path))
              if f.endswith(".safetensors")] if os.path.isdir(path) else [path])
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    out = {}
    for fp in files:
        sf = SafeFile(fp)
        for n in sf.names():
            if n in out:
                raise FormatError(f"duplicate tensor {n} across shards")
            out[n] = sf
    return out
