"""The computer: CPU cores, memory and graphics card, and how much of them to use.

DELTAPACK_THREADS=N limits the threads, DELTAPACK_DEVICE=cpu|cuda chooses where the math is
done (both also as options: --threads, --device). Neither changes what is written."""
from __future__ import annotations

import ctypes
import functools
import math
import os
import sys
from dataclasses import dataclass

_threads: int | None = None       # set_threads()
_device: str | None = None        # set_device()


def _read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except (OSError, ValueError):
        return ""


@functools.lru_cache(maxsize=1)
def _quota() -> float:
    """CPU time a container may use, in cores (docker --cpus)."""
    limit, _, period = _read("/sys/fs/cgroup/cpu.max").partition(" ")            # cgroup v2
    if not period:
        limit = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")                     # v1
        period = _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    try:
        cores = int(limit) / int(period)
    except (ValueError, ZeroDivisionError):                                      # "max"
        return math.inf
    return cores if cores > 0 else math.inf


def cores() -> int:
    """CPU cores this process may use."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:                                 # macOS, Windows
        n = os.cpu_count()
    return max(1, min(n or 1, math.ceil(min(_quota(), 1 << 20))))


def memory() -> tuple[int, int]:
    """(all, free) memory in bytes, of the container if it has a limit; (0, 0) if unknown."""
    total = free = 0
    if sys.platform.startswith("linux"):
        info = dict(line.split(":", 1) for line in _read("/proc/meminfo").splitlines() if ":" in line)
        try:
            total = int(info["MemTotal"].split()[0]) * 1024
            free = int(info.get("MemAvailable", info["MemFree"]).split()[0]) * 1024
        except (KeyError, ValueError, IndexError):
            return 0, 0
        for limit, used, stat, cache in (
                ("memory.max", "memory.current", "memory.stat", "inactive_file"),
                ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes",
                 "memory/memory.stat", "total_inactive_file")):
            limit, used = (_read("/sys/fs/cgroup/" + f) for f in (limit, used))
            if limit.isdigit() and used.isdigit() and int(limit) < total:
                held = dict(x.split() for x in _read("/sys/fs/cgroup/" + stat).splitlines()
                            if len(x.split()) == 2).get(cache, "0")     # given back when needed
                total = int(limit)
                free = min(free, max(0, total - int(used) + int(held)))
    elif sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]
        s = Status()
        s.length = ctypes.sizeof(s)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            total, free = s.total, s.free
    else:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            free = total // 2                              # not known without another package
        except (ValueError, OSError, AttributeError):
            pass
    return total, free


EACH = 100 << 20          # memory to have for each thread
MOST = 64                 # threads, however many cores there are


def _number(name: str, value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"{name} must be a whole number from 1 up, not {value!r}")
    return n


def set_threads(n: int | None) -> None:
    """Use n threads (None: choose)."""
    global _threads
    _threads = None if n is None else _number("--threads", str(n))


@functools.lru_cache(maxsize=1)
def _by_memory() -> int:
    free = memory()[1]
    return max(1, free // EACH) if free else MOST


def threads() -> int:
    """Threads to use: as set, or one per core, fewer if there is little memory."""
    if _threads:
        return _threads
    env = os.environ.get("DELTAPACK_THREADS")
    if env:
        return _number("DELTAPACK_THREADS", env)
    return min(cores(), _by_memory(), MOST)


def room() -> int:
    """Memory (bytes) that several tensors at once may take together."""
    free = memory()[1]
    return min(free // 4, 512 * threads() << 20) if free else 1 << 30


# ------------------------------------------------------------------ graphics card

@dataclass(frozen=True)
class Card:
    name: str
    memory: int                    # bytes


@functools.lru_cache(maxsize=1)
def card() -> Card | None:
    """The first NVIDIA card this process may use. Asks the driver itself: loading PyTorch
    only to find that there is none would take seconds."""
    lib = None
    for name in ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.WinDLL(name) if sys.platform == "win32" else ctypes.CDLL(name)
            break
        except (OSError, AttributeError):
            continue
    if lib is None:
        return None
    try:
        count, dev, size = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_size_t(0)
        name = ctypes.create_string_buffer(128)
        if (lib.cuInit(0) or lib.cuDeviceGetCount(ctypes.byref(count)) or count.value < 1
                or lib.cuDeviceGet(ctypes.byref(dev), 0)
                or lib.cuDeviceGetName(name, 128, dev)
                or lib.cuDeviceTotalMem_v2(ctypes.byref(size), dev)):
            return None
    except (AttributeError, OSError):
        return None
    return Card(name.value.decode(errors="replace"), size.value)


def set_device(name: str | None) -> None:
    """Where the math is done: "cpu", "cuda", "cuda:1", ... (None or "auto": choose)."""
    global _device
    if name not in (None, "auto", "cpu", "cuda") and not str(name).startswith("cuda:"):
        raise ValueError(f"--device must be auto, cpu or cuda, not {name!r}")
    _device = None if name == "auto" else name


def wanted_device() -> str:
    """"cpu", "cuda" (or "cuda:N") if asked for, or "auto"."""
    return _device or os.environ.get("DELTAPACK_DEVICE", "").strip().lower() or "auto"


def summary() -> str:
    """One line about this computer."""
    from . import __version__
    n, use, (total, free) = cores(), threads(), memory()
    parts = [f"deltapack {__version__}", f"{n} CPU core{'s' * (n != 1)}"
             + (f" ({use} thread{'s' * (use != 1)} used)" if use != n else "")]
    if total:
        parts.append(f"{total / 2**30:.0f} GB memory ({free / 2**30:.0f} GB free)")
    c = card()
    parts.append(f"{c.name} ({c.memory / 2**30:.0f} GB)" if c else "no CUDA graphics card")
    return " · ".join(parts)
