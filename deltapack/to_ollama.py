"""`deltapack ollama`: put base + deltas into Ollama in one step (GGUF export, then
`ollama create`). Ollama keeps its own copy, so the GGUF file is deleted after."""
from __future__ import annotations

import os
import re
import shutil
import subprocess

from .gguf_import import is_gguf, model_name

INSTALL = "https://ollama.com/download"


def binary() -> list[str]:
    """The command that runs ollama ($DELTAPACK_OLLAMA, else `ollama` on PATH)."""
    exe = os.environ.get("DELTAPACK_OLLAMA") or shutil.which("ollama")
    if not exe:
        raise ValueError(f"Ollama isn't installed (or not on PATH): {INSTALL}. To write the "
                         "GGUF file for it yourself: deltapack gguf PACK... -o model.gguf")
    return [exe]


def check_running(exe: list[str]) -> None:
    """Fail early, before a long export, if the Ollama server isn't up."""
    try:
        r = subprocess.run(exe + ["list"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ValueError(f"couldn't run {exe[0]}: {e}") from None
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()
        raise ValueError("Ollama is installed but not answering"
                         + (f" ({msg[-1]})" if msg else "")
                         + ": start it (open the Ollama app, or run `ollama serve`)")


def default_name(view, strength: float | None = None) -> str:
    """An Ollama model name from what the packs make: 'org/Model-7B' -> 'model-7b';
    a strength becomes the tag."""
    ref = view.meta.get("target_id") or view.meta.get("source") or "model"
    if is_gguf(ref):
        ref = model_name(ref)
    name = ref.rstrip("/").split("/")[-1].split("@")[0].lower()
    name = re.sub(r"[^a-z0-9._-]+", "-", name).strip("-._") or "model"
    if strength is not None and float(strength) != 1.0:
        name += f":strength-{float(strength):g}"
    return name


def check_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*(/[\w.-]+)?(:[\w.-]+)?", name):
        raise ValueError(f"{name!r} isn't a valid Ollama model name (letters, digits, '.', "
                         "'-', '_'; an optional ':tag')")
    return name


def create(exe: list[str], name: str, folder: str, modelfile: str, quiet: bool = False) -> None:
    """`ollama create NAME -f Modelfile` in `folder` (the Modelfile names the GGUF
    file relatively)."""
    r = subprocess.run(exe + ["create", name, "-f", os.path.basename(modelfile)], cwd=folder,
                       capture_output=quiet, text=True)
    if r.returncode != 0:
        detail = ((r.stderr or r.stdout or "").strip().splitlines() or [""])[-1] if quiet else ""
        raise ValueError(f"ollama create failed{': ' + detail if detail else ''}")
