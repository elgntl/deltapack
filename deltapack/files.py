"""Non-weight model files carried inside packs (SPEC §4.4): config, tokenizer,
chat template, generation config. They make a pack a complete model.

Only small top-level text/data files are taken (never code: no *.py), each under
MAX_FILE bytes. Each file is stored as a uint8 entry `__files__/<name>`;
metadata `files` maps name -> sha256, and `files_root` is root_hash() over them.
"""
from __future__ import annotations

import hashlib
import os
import re

SUFFIXES = (".json", ".txt", ".model", ".jinja", ".tiktoken")
SKIP = re.compile(r".*\.safetensors\.index\.json$|^\.")
NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
MAX_FILE = 64 << 20
PREFIX = "__files__/"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_name(name: str) -> str:
    if not NAME_OK.match(name) or ".." in name:
        raise ValueError(f"unsafe file name in pack: {name!r}")
    return name


def collect(model_path: str) -> dict[str, bytes]:
    """Small model files next to the weights (top level of the model directory,
    or of the directory holding a single weights file)."""
    d = model_path if os.path.isdir(model_path) else os.path.dirname(os.path.abspath(model_path))
    out = {}
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if (os.path.isfile(p) and f.endswith(SUFFIXES) and not SKIP.match(f)
                and NAME_OK.match(f) and os.path.getsize(p) <= MAX_FILE):
            with open(p, "rb") as fh:
                out[f] = fh.read()
    return out


def weights_name(model_path: str) -> str:
    """Stem of the weights file(s): 'model', 'diffusion_pytorch_model', ..."""
    if os.path.isdir(model_path):
        names = sorted(f for f in os.listdir(model_path) if f.endswith(".safetensors"))
        name = names[0] if names else "model.safetensors"
    else:
        name = os.path.basename(model_path)
    stem = name[: -len(".safetensors")]
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)   # shards
    stem = re.sub(r"\.(fp16|bf16|fp32|non_ema)$", "", stem)  # diffusers variants
    return stem or "model"
