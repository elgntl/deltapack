"""`deltapack doctor`: what is installed, what works, and the exact command for
what doesn't. Offline, quick, and never fails."""
from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys

from . import __version__, hw


def _version(mod: str) -> str | None:
    try:
        m = importlib.import_module(mod)
    except Exception:
        return None
    return getattr(m, "__version__", "") or "installed"


def _torch() -> tuple[str | None, str]:
    """(version, what it can run on)."""
    v = _version("torch")
    if not v:
        return None, ""
    import torch
    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "a GPU"
        return v, f"GPU: {name} (CUDA {torch.version.cuda})" if torch.version.cuda else \
            f"GPU: {name}"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return v, "GPU: Apple (mps)"
    return v, "CPU only (no CUDA or Apple GPU found)"


def _hf_login() -> str:
    try:
        from huggingface_hub import get_token
        return "a token is set (push works if it can write)" if get_token() else \
            "no token: fine for downloads; to push: hf auth login"
    except Exception:
        return "can't tell"


def _llama_cpp() -> tuple[bool, str]:
    from . import gguf_export as G
    path = os.environ.get("DELTAPACK_LLAMA_CPP")
    if path:
        ok = os.path.exists(os.path.join(path, "convert_hf_to_gguf.py"))
        return ok, path if ok else f"{path} (DELTAPACK_LLAMA_CPP) has no convert_hf_to_gguf.py"
    d = G._cache_dir()
    if os.path.exists(os.path.join(d, "convert_hf_to_gguf.py")):
        return True, d
    return True, "downloaded the first time you export (needs github.com)"


def _ollama() -> tuple[str, str]:
    """(state, detail): state is ok / off / missing."""
    exe = os.environ.get("DELTAPACK_OLLAMA") or shutil.which("ollama")
    if not exe:
        return "missing", "not installed: https://ollama.com/download"
    try:
        v = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=15)
        ver = (v.stdout or v.stderr).strip().splitlines()[-1].replace("ollama version is", "")
        up = subprocess.run([exe, "list"], capture_output=True, text=True, timeout=15)
    except Exception as e:
        return "missing", f"{exe} doesn't run ({type(e).__name__})"
    if up.returncode != 0:
        return "off", f"{ver.strip()} installed, not running: open the Ollama app or run `ollama serve`"
    return "ok", f"{ver.strip()}, running"


def _free(path: str) -> str:
    while path and not os.path.exists(path):
        path = os.path.dirname(path)
    try:
        return f"{shutil.disk_usage(path).free / 1e9:.0f} GB free"
    except OSError:
        return "free space unknown"


def _python() -> str:
    """How to run this Python: its short name if that is what PATH finds, else its
    full path (a venv that isn't active, say), so the fixes install in the right place."""
    exe = sys.executable or "python"
    short = os.path.basename(exe)
    found = shutil.which(short)
    if found and os.path.abspath(found) == os.path.abspath(exe):
        return short
    return f'"{exe}"' if " " in exe else exe


def report() -> tuple[list[tuple[str, str, str]], list[str]]:
    """([(mark, what, detail)], [commands to fix things])."""
    rows, fixes = [], []
    pip = f"{_python()} -m pip install"

    def row(ok, what, detail=""):
        rows.append(("ok" if ok is True else "--" if ok is None else "!!", what, detail))

    use, (total, free) = hw.threads(), hw.memory()
    row(True, "processor", f"{hw.cores()} cores, {use} thread{'s' * (use != 1)} used "
                           "(--threads N or DELTAPACK_THREADS changes it)")
    if total:
        row(True, "memory", f"{total / 2**30:.0f} GB, {free / 2**30:.0f} GB free")
    tv, dev = _torch()
    card = hw.card()
    if card is None:
        row(None, "graphics card", "no NVIDIA card found: the CPU does the math")
    else:
        what = f"{card.name}, {card.memory / 2**30:.0f} GB"
        if "CUDA" in dev.partition("(")[2] and dev.startswith("GPU"):
            row(True, "graphics card", f"{what}: does the math of base, make and merge for "
                                       "large models (--device cpu or cuda chooses)")
        else:
            row(None, "graphics card", f"{what}, not used: " + (
                "this PyTorch has no CUDA, see https://pytorch.org/get-started" if tv else
                "it needs PyTorch"))
    row(True, "numpy", _version("numpy") or "?")
    hub = _version("huggingface_hub")
    row(bool(hub) or False, "huggingface_hub", f"{hub}; {_hf_login()}" if hub else
        "missing: Hugging Face names won't work")
    if not hub:
        fixes.append(f'{pip} huggingface_hub')
    tf = _version("transformers")
    if tv:
        row(True, "torch", f"{tv}; {dev}")
    else:
        row(None, "torch", "not installed: chat, serve and load need it")
    row(True if tf else None, "transformers", tf or "not installed: chat, serve and load need it")
    if not (tv and tf):
        if not tv and card is None and sys.platform.startswith("linux"):
            fixes.append(f"{pip} torch --index-url https://download.pytorch.org/whl/cpu"
                         "   # CPU-only torch: a much smaller download")
        fixes.append(f'{pip} "deltapack[torch]"')
    gg = [m for m in ("sentencepiece", "yaml") if not _version(m)]
    ok, where = _llama_cpp()
    row(False if not ok else None if gg else True, "GGUF export", where if not gg else
        f"needs {', '.join('pyyaml' if m == 'yaml' else m for m in gg)}")
    if gg:
        fixes.append(f'{pip} "deltapack[gguf]"')
    state, detail = _ollama()
    row({"ok": True, "off": False, "missing": None}[state], "Ollama", detail)
    sign = _version("cryptography")
    row(True if sign else None, "signing", sign or "not installed (only to sign packs)")
    try:
        from .hub import _cache_dir
        cache = _cache_dir()
    except Exception:
        cache = os.path.expanduser("~")
    row(True, "disk", f"{_free(cache)} for downloads ({cache})")
    return rows, fixes


def run() -> int:
    print(f"deltapack {__version__}, Python {platform.python_version()} on "
          f"{platform.system()} {platform.machine()}\n")
    rows, fixes = report()
    w = max(len(r[1]) for r in rows)
    for mark, what, detail in rows:
        print(f"  {mark}  {what.ljust(w)}  {detail}")
    print("\n  ok = works   -- = optional, not set up   !! = needs attention")
    if fixes:
        print("\nto fix:")
        for f in fixes:
            print(f"  {f}")
    else:
        print("\neverything is set up")
    return 0
