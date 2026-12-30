"""Optional native C++17 acceleration layer for deltapack v4.

Provides 4-way interleaved rANS (DP4R), single-pass fused apply kernels for grid4,
grid8, and fine/auto-v4 layers, and fast q4g/q8g quantize/dequant routines.
Automatically falls back to pure NumPy if the shared library is not built.
"""
from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import threading
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_LIB_NAME = "libdeltapack_v4.dylib" if platform.system() == "Darwin" else (
    "deltapack_v4.dll" if platform.system() == "Windows" else "libdeltapack_v4.so"
)
_LIB_PATH = _HERE / _LIB_NAME
_lib = None
_tried = False
_lock = threading.Lock()


def _load_lib():
    """The library, or None. Threads that ask while it loads wait for the answer."""
    global _tried
    if _tried:
        return _lib
    with _lock:
        if not _tried:
            _build_and_load()
            _tried = True
    return _lib


def _build_and_load():
    global _lib
    if os.environ.get("DELTAPACK_NO_NATIVE", "") == "1":
        return None
    source = _HERE / "v4core.cpp"
    stale = (_LIB_PATH.exists() and source.exists()
             and source.stat().st_mtime > _LIB_PATH.stat().st_mtime)
    if stale or not _LIB_PATH.exists():
        # Try compiling once on demand if a C++ compiler is available (skip on Windows).
        src = _HERE / "v4core.cpp"
        if src.exists() and platform.system() != "Windows":
            cxx = os.environ.get("CXX", "g++")
            flag = "-dynamiclib" if platform.system() == "Darwin" else "-shared"
            try:
                # Prefer OpenMP when the toolchain supports it (ignored if unavailable).
                cmd = [cxx, "-O3", "-march=native", "-std=c++17", "-fPIC", flag, "-o", str(_LIB_PATH), str(src)]
                try:
                    subprocess.run([cxx, "-fopenmp", "-E", "-"], input=b"", check=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    cmd.insert(1, "-fopenmp")
                except (OSError, subprocess.SubprocessError):
                    pass
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except (OSError, subprocess.SubprocessError):
                return None
    if not _LIB_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
    except OSError:
        return None

    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_i16p = ctypes.POINTER(ctypes.c_int16)
    c_u16p = ctypes.POINTER(ctypes.c_uint16)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_sz = ctypes.c_size_t

    lib.dp_rans_max_size.argtypes = [c_sz]
    lib.dp_rans_max_size.restype = c_sz

    lib.dp_rans_encode.argtypes = [c_u8p, c_sz, c_u8p, c_sz]
    lib.dp_rans_encode.restype = c_sz

    lib.dp_rans_peek_size.argtypes = [c_u8p, c_sz]
    lib.dp_rans_peek_size.restype = ctypes.c_int64

    lib.dp_rans_decode.argtypes = [c_u8p, c_sz, c_u8p, c_sz]
    lib.dp_rans_decode.restype = ctypes.c_int64

    lib.dp_rans_encode_split2.argtypes = [c_u8p, c_sz, c_u8p, c_sz]
    lib.dp_rans_encode_split2.restype = c_sz

    lib.dp_rans_peek_split2_size.argtypes = [c_u8p, c_sz]
    lib.dp_rans_peek_split2_size.restype = ctypes.c_int64

    lib.dp_rans_decode_split2.argtypes = [c_u8p, c_sz, c_u8p, c_sz]
    lib.dp_rans_decode_split2.restype = ctypes.c_int64

    lib.dp_fine_apply_fused.argtypes = [
        c_i8p, c_sz, ctypes.c_int32, ctypes.c_int32,
        c_u8p, c_sz, ctypes.c_int, c_i16p, c_sz, c_i8p,
    ]
    lib.dp_fine_apply_fused.restype = ctypes.c_int

    lib.dp_fine_apply_rans_fused.argtypes = [
        c_i8p, c_sz, ctypes.c_int32, ctypes.c_int32,
        c_u8p, c_sz, ctypes.c_int, c_i16p, c_sz, c_i8p,
    ]
    lib.dp_fine_apply_rans_fused.restype = ctypes.c_int

    lib.dp_fine_encode_v4_symbols.argtypes = [
        c_i16p, c_sz, ctypes.c_int, c_u8p, c_i16p, ctypes.POINTER(c_sz),
    ]
    lib.dp_fine_encode_v4_symbols.restype = c_sz

    lib.dp_fine_apply_v4_sym_rans_fused.argtypes = [
        c_i8p, c_sz, ctypes.c_int32, ctypes.c_int32,
        c_u8p, c_sz, ctypes.c_int, c_i16p, c_sz, c_i8p,
    ]
    lib.dp_fine_apply_v4_sym_rans_fused.restype = ctypes.c_int

    lib.dp_grid4_apply_raw.argtypes = [c_i8p, c_sz, c_u8p, c_sz, c_i8p, c_sz, c_i8p]
    lib.dp_grid4_apply_raw.restype = ctypes.c_int

    lib.dp_grid8_apply_diff.argtypes = [c_i8p, c_sz, c_i16p, c_i8p]
    lib.dp_grid8_apply_diff.restype = ctypes.c_int

    lib.dp_dequant_q4g.argtypes = [c_i8p, c_u16p, c_sz, c_sz, c_u16p]
    lib.dp_dequant_q4g.restype = None

    lib.dp_quantize_q4g_search.argtypes = [c_f32p, c_sz, c_sz, c_i8p, c_u16p]
    lib.dp_quantize_q4g_search.restype = None

    lib.dp_quantize_q8g.argtypes = [c_f32p, c_sz, c_sz, c_i8p, c_u16p]
    lib.dp_quantize_q8g.restype = None

    # A library built from an older source has no encoder kernels: use NumPy for those.
    if hasattr(lib, "dp_fine_best"):
        lib.dp_fine_best.argtypes = [c_f32p, c_f32p, c_sz, c_f32p, ctypes.c_int,
                                     ctypes.c_float, c_f32p]
        lib.dp_fine_best.restype = None
        lib.dp_fine_count.argtypes = [c_f32p, c_sz, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        lib.dp_fine_count.restype = None

    _lib = lib
    return _lib


def available() -> bool:
    return _load_lib() is not None


def _as_u8_ptr(buf) -> tuple[ctypes.POINTER(ctypes.c_uint8), int]:
    arr = np.frombuffer(buf, dtype=np.uint8)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), arr.size


def rans_encode(data) -> bytes:
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("native deltapack v4 library is not available")
    src_arr = np.frombuffer(data, dtype=np.uint8)
    if not src_arr.flags.c_contiguous:
        src_arr = np.ascontiguousarray(src_arr)
    cap = lib.dp_rans_max_size(src_arr.size)
    dst = np.empty(cap, dtype=np.uint8)
    written = lib.dp_rans_encode(
        src_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        src_arr.size,
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cap,
    )
    if written == 0:
        raise RuntimeError("rANS encode failed")
    return dst[:written].tobytes()


def rans_decode(data, limit: int) -> bytes:
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("native deltapack v4 library is not available")
    src_ptr, src_len = _as_u8_ptr(data)
    raw_sz = lib.dp_rans_peek_size(src_ptr, src_len)
    if raw_sz < 0:
        raise ValueError("corrupt DP4R stream")
    if raw_sz > limit:
        raise ValueError("stream larger than allowed")
    dst = np.empty(raw_sz, dtype=np.uint8)
    got = lib.dp_rans_decode(
        src_ptr, src_len,
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        raw_sz,
    )
    if got != raw_sz:
        raise ValueError(f"corrupt DP4R stream (code {got})")
    return dst.tobytes()


def rans_encode_split2(data) -> bytes:
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("native deltapack v4 library is not available")
    src_arr = np.frombuffer(data, dtype=np.uint8)
    if not src_arr.flags.c_contiguous:
        src_arr = np.ascontiguousarray(src_arr)
    cap = src_arr.size + 4096 + 16
    dst = np.empty(cap, dtype=np.uint8)
    written = lib.dp_rans_encode_split2(
        src_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        src_arr.size,
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cap,
    )
    if written == 0:
        raise RuntimeError("rANS split2 encode failed")
    return dst[:written].tobytes()


def rans_decode_split2(data, limit: int) -> bytes:
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("native deltapack v4 library is not available")
    src_ptr, src_len = _as_u8_ptr(data)
    raw_sz = lib.dp_rans_peek_split2_size(src_ptr, src_len)
    if raw_sz < 0:
        raise ValueError("corrupt DP4S stream")
    if raw_sz > limit:
        raise ValueError("stream larger than allowed")
    dst = np.empty(raw_sz, dtype=np.uint8)
    got = lib.dp_rans_decode_split2(
        src_ptr, src_len,
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        raw_sz,
    )
    if got != raw_sz:
        raise ValueError(f"corrupt DP4S stream (code {got})")
    return dst.tobytes()


def quantize_q4g_search(w32: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray] | None:
    lib = _load_lib()
    if lib is None:
        return None
    w = np.ascontiguousarray(w32, dtype=np.float32)
    m, n = w.shape
    ngroups = (m * n) // group
    q = np.empty((m, n), dtype=np.int8)
    s = np.empty((m, n // group), dtype=np.float16)
    lib.dp_quantize_q4g_search(
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ngroups, group,
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )
    return q, s


def quantize_q8g(w32: np.ndarray, group: int = 32) -> tuple[np.ndarray, np.ndarray] | None:
    lib = _load_lib()
    if lib is None:
        return None
    w = np.ascontiguousarray(w32, dtype=np.float32)
    m, n = w.shape
    ngroups = (m * n) // group
    q = np.empty((m, n), dtype=np.int8)
    s = np.empty((m, n // group), dtype=np.float16)
    lib.dp_quantize_q8g(
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ngroups, group,
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )
    return q, s


def dequant_q4g(q: np.ndarray, s: np.ndarray, group: int) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    qc = np.ascontiguousarray(q, dtype=np.int8)
    sc = np.ascontiguousarray(s, dtype=np.float16)
    out = np.empty(qc.shape, dtype=np.float16)
    lib.dp_dequant_q4g(
        qc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        sc.size, group,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )
    return out


def grid4_apply_raw(q_base: np.ndarray, mask: np.ndarray, vals: np.ndarray) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    qb = np.ascontiguousarray(q_base.reshape(-1), dtype=np.int8)
    mk = np.ascontiguousarray(mask.reshape(-1), dtype=np.uint8)
    vl = np.ascontiguousarray(vals.reshape(-1), dtype=np.int8)
    out = np.empty(qb.size, dtype=np.int8)
    rc = lib.dp_grid4_apply_raw(
        qb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), qb.size,
        mk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), mk.size,
        vl.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), vl.size,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
    )
    if rc == -3:
        raise ValueError("applied code out of range")
    if rc != 0:
        raise ValueError("value count does not match mask")
    return out.reshape(q_base.shape)


def grid8_apply_diff(q_base: np.ndarray, diff: np.ndarray) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    qb = np.ascontiguousarray(q_base.reshape(-1), dtype=np.int8)
    df = np.ascontiguousarray(diff.reshape(-1), dtype="<i2")
    out = np.empty(qb.size, dtype=np.int8)
    rc = lib.dp_grid8_apply_diff(
        qb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), qb.size,
        df.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
    )
    if rc != 0:
        raise ValueError("applied code out of range")
    return out.reshape(q_base.shape)


def fine_apply_fused(q_base: np.ndarray, t: int, k: int, codes: bytes, wide: bool,
                     far: np.ndarray) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    qb = np.ascontiguousarray(q_base.reshape(-1), dtype=np.int8)
    cd = np.frombuffer(codes, dtype=np.uint8)
    fr = np.ascontiguousarray(far.reshape(-1), dtype="<i2")
    out = np.empty(qb.size, dtype=np.int8)
    rc = lib.dp_fine_apply_fused(
        qb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), qb.size,
        t, k,
        cd.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), cd.size,
        1 if wide else 0,
        fr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), fr.size,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
    )
    if rc != 0:
        raise ValueError(f"fine fused apply failed (code {rc})")
    return out.reshape(q_base.shape)


def fine_apply_rans_fused(q_base: np.ndarray, t: int, k: int, codes_rans: bytes, wide: bool,
                          far: np.ndarray) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    qb = np.ascontiguousarray(q_base.reshape(-1), dtype=np.int8)
    cr, cr_len = _as_u8_ptr(codes_rans)
    fr = np.ascontiguousarray(far.reshape(-1), dtype="<i2")
    out = np.empty(qb.size, dtype=np.int8)
    rc = lib.dp_fine_apply_rans_fused(
        qb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), qb.size,
        t, k, cr, cr_len, 1 if wide else 0,
        fr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), fr.size,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
    )
    if rc != 0:
        raise ValueError(f"fine rANS fused apply failed (code {rc})")
    return out.reshape(q_base.shape)


def fine_encode_v4_symbols(j: np.ndarray, wide: bool) -> tuple[bytes, bytes]:
    """Encode j directly as 4-way rANS symbol stream (no nibble pairing) + rANS far escapes."""
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("native deltapack v4 library is not available")
    jc = np.ascontiguousarray(j.reshape(-1), dtype="<i2")
    n = jc.size
    sym_buf = np.empty(n, dtype=np.uint8)
    far_buf = np.empty(n, dtype="<i2")
    far_count = ctypes.c_size_t(0)
    lib.dp_fine_encode_v4_symbols(
        jc.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), n,
        1 if wide else 0,
        sym_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        far_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        ctypes.byref(far_count),
    )
    return rans_encode(sym_buf), rans_encode(far_buf[:far_count.value].tobytes())


def fine_apply_v4_sym_rans_fused(q_base: np.ndarray, t: int, k: int, sym_rans: bytes, wide: bool,
                                 far_vals: np.ndarray) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None:
        return None
    qb = np.ascontiguousarray(q_base.reshape(-1), dtype=np.int8)
    sr, sr_len = _as_u8_ptr(sym_rans)
    fr = np.ascontiguousarray(far_vals.reshape(-1), dtype="<i2")
    out = np.empty(qb.size, dtype=np.int8)
    rc = lib.dp_fine_apply_v4_sym_rans_fused(
        qb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), qb.size,
        t, k, sr, sr_len, 1 if wide else 0,
        fr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), fr.size,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
    )
    if rc != 0:
        raise ValueError(f"fine v4 symbol rANS apply failed (code {rc})")
    return out.reshape(q_base.shape)


def _f32p(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def fine_best(y, m, bits, price, top: int) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None or not hasattr(lib, "dp_fine_best"):
        return None
    y, m = np.broadcast_arrays(y, m)
    y = np.ascontiguousarray(y, np.float32)
    m = np.ascontiguousarray(m, np.float32)
    bits = np.ascontiguousarray(bits, np.float32)
    out = np.empty(y.shape, np.float32)
    lib.dp_fine_best(_f32p(y), _f32p(m), y.size, _f32p(bits), top, price, _f32p(out))
    return out


def fine_count(j, top: int) -> np.ndarray | None:
    lib = _load_lib()
    if lib is None or not hasattr(lib, "dp_fine_count") or j.dtype != np.float32:
        return None
    j = np.ascontiguousarray(j)
    hist = np.empty(2 * top + 1, np.int64)
    lib.dp_fine_count(_f32p(j), j.size, top, hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
    return hist
