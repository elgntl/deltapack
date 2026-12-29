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

from . import status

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


def from_bytes(name: str, dtype: str, shape: tuple, data: bytes) -> TensorRef:
    return TensorRef(name, dtype, shape, np.frombuffer(data, _NP[dtype]).reshape(shape))


def to_f32(t: TensorRef) -> np.ndarray:
    if t.dtype == "BF16":
        return (t.array.astype(np.uint32) << 16).view(np.float32)
    if t.dtype not in FLOAT_DTYPES:
        raise TypeError(f"{t.name}: not a float tensor ({t.dtype})")
    return t.array.astype(np.float32)


class Rows:
    """A float matrix whose rows are computed as fp32 when they are asked for:
    r[start:stop]. np.asarray(r) is the whole of it."""

    def __init__(self, shape, read, raw=None):
        """raw: (dtype, matrix as stored), if the rows are nothing but that."""
        self.shape, self.read, self.raw = tuple(int(x) for x in shape), read, raw
        self.size = self.shape[0] * self.shape[1]

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows: slice) -> np.ndarray:
        return self.read(rows)

    def __array__(self, dtype=None, copy=None):
        a = self.read(slice(None))
        return a if dtype is None else a.astype(dtype, copy=False)


def rows(t: TensorRef) -> Rows:
    """A tensor as a matrix [out, in*prod(kernel)], converted a few rows at a time."""
    if t.dtype not in FLOAT_DTYPES:
        raise TypeError(f"{t.name}: not a float tensor ({t.dtype})")
    a = t.array.reshape(t.shape[0], -1)

    def read(p):
        part = a[p]
        return to_f32(TensorRef(t.name, t.dtype, part.shape, part))

    return Rows(a.shape, read, (t.dtype, a))


def same_bytes(t: TensorRef, u: TensorRef) -> bool:
    """Do two tensors hold the very same bytes?"""
    if (t.dtype, tuple(t.shape)) != (u.dtype, tuple(u.shape)):
        return False
    a, b = (np.ascontiguousarray(x.array).reshape(-1).view(np.uint8) for x in (t, u))
    return all(np.array_equal(a[i:i + COMPARE], b[i:i + COMPARE])
               for i in range(0, a.size, COMPARE))


COMPARE = 1 << 20            # bytes compared at a time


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
        if not isinstance(self.metadata, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in self.metadata.items()):
            raise FormatError("bad __metadata__")
        self._base = 8 + n
        self._buf_len = size - self._base
        self._mm = np.memmap(path, dtype=np.uint8, mode="r") if size > 0 else None
        self.entries = {}
        for name, e in header.items():
            try:
                dt, shape, offs = e["dtype"], e["shape"], e["data_offsets"]
                ok = (isinstance(dt, str) and isinstance(shape, list) and isinstance(offs, list)
                      and len(offs) == 2 and all(type(x) is int and x >= 0 for x in shape + offs))
            except (KeyError, TypeError):
                ok = False
            if not ok:
                raise FormatError(f"{name}: malformed tensor entry")
            shape, (a, b) = tuple(shape), offs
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

    def close(self):
        """Drop this object's memory map (views from get() keep it until they go)."""
        self._mm = None

    def get(self, name: str) -> TensorRef:
        dt, shape, a, b = self.entries[name]
        view = self._mm[self._base + a: self._base + b].view(_NP[dt]).reshape(shape)
        return TensorRef(name, dt, shape, view)

    def get_bytes(self, name: str) -> bytes:
        dt, shape, a, b = self.entries[name]
        return bytes(self._mm[self._base + a: self._base + b])


_OPEN_WRITERS: dict = {}     # path -> Writer not yet closed (see abort_open)


def abort_open(path: str) -> None:
    """Close and delete the temp file of an unfinished Writer for `path` (Windows
    can't delete a file that is still open)."""
    w = _OPEN_WRITERS.get(os.path.abspath(path))
    if w is not None:
        w.abort()


class Writer:
    """Streaming safetensors writer: tensor bytes go to a temp file as they are
    added, so a pack never has to fit in RAM. Use like a dict, then close()."""

    CHUNK = 1 << 24

    def __init__(self, path: str):
        self.path = path
        self._tmp_data = path + ".data.tmp"
        self._f = open(self._tmp_data, "wb")
        self._header, self._off, self._move = {}, 0, None
        _OPEN_WRITERS[os.path.abspath(path)] = self

    def __setitem__(self, name, value):
        dt, shape, data = value if isinstance(value, tuple) else (
            _FROM_NP[np.ascontiguousarray(value).dtype], value.shape,
            bytes_of(value))
        if name in self._header:
            raise ValueError(f"duplicate tensor {name}")
        self._f.write(data)
        self._header[name] = {"dtype": dt, "shape": list(shape),
                              "data_offsets": [self._off, self._off + len(data)]}
        self._off += len(data)

    def saving(self, progress):
        """The step that ends with close() begins; what is small is still to be added."""
        self._move = status.step(progress, "Saving", self._off)
        return self._move

    def move(self, text: str):
        """What is being added now, while the data waits to be saved."""
        self._move(0, text)

    def close(self, metadata: dict | None = None, progress=None):
        """Finish in place: shift the data up by the header size (back to front,
        so a pack needs its own size on disk, not twice it), write the header,
        then publish atomically."""
        move = self._move or self.saving(progress)
        self._f.close()
        header = dict(self._header)
        if metadata:
            header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
        prefix = _header_bytes(header)
        shift, chunk = len(prefix), self.CHUNK
        with open(self._tmp_data, "r+b") as f:
            end = self._off
            while end > 0:
                start = max(0, end - chunk)
                f.seek(start)
                buf = f.read(end - start)
                f.seek(start + shift)
                f.write(buf)
                end = start
                move(self._off - end)
            f.seek(0)
            f.write(prefix)
            f.flush()
            os.fsync(f.fileno())
        os.replace(self._tmp_data, self.path)  # atomic publish
        _OPEN_WRITERS.pop(os.path.abspath(self.path), None)

    def abort(self):
        _OPEN_WRITERS.pop(os.path.abspath(self.path), None)
        self._f.close()
        for p in (self._tmp_data, self.path + ".tmp"):
            if os.path.exists(p):
                os.remove(p)


def bytes_of(a: np.ndarray):
    """An array's bytes, copied only if they aren't in one piece."""
    return memoryview(np.ascontiguousarray(a)).cast("B") if a.size else b""


def _header_bytes(header) -> bytes:
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    return struct.pack("<Q", len(hb)) + hb


def rewrite_metadata(path: str, updates: dict):
    """Add/replace __metadata__ keys; tensor bytes are copied unchanged. The
    file must not be open elsewhere in this process on Windows."""
    sf = SafeFile(path)
    header = {n: {"dtype": dt, "shape": list(sh), "data_offsets": [a, b]}
              for n, (dt, sh, a, b) in sf.entries.items()}
    header["__metadata__"] = {**sf.metadata, **{k: str(v) for k, v in updates.items()}}
    start = sf._base
    sf.close()
    del sf
    if os.name == "nt":
        import gc
        gc.collect()               # drop views of the file still waiting in cycles
    tmp = path + ".tmp"
    with open(tmp, "wb") as f, open(path, "rb") as src:
        f.write(_header_bytes(header))
        src.seek(start)
        while chunk := src.read(1 << 24):
            f.write(chunk)
    os.replace(tmp, path)  # atomic publish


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
    """A model = one .safetensors file or a directory of shards (or a GGUF file opened
    with gguf_import). Returns name -> the file it is in."""
    if hasattr(path, "open_model"):
        return path.open_model()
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
