"""Non-weight model files carried inside packs (SPEC §4.4): config, tokenizer,
chat template, generation config. They make a pack a complete model.

Only small top-level text/data files are taken (never code: no *.py), each under
MAX_FILE bytes. Each file is stored as a uint8 entry `__files__/<name>`;
metadata `files` maps name -> sha256, and `files_root` is root_hash() over them.

A delta stores a changed file as a patch: copies from the parent's file and the new
text between them, compressed. A tokenizer.json that a training script saved again is
megabytes long but differs from the base's in a few lines.
"""
from __future__ import annotations

import hashlib
import lzma
import os
import re
import struct

import numpy as np

from .quant import unz
from .st import FormatError

SUFFIXES = (".json", ".txt", ".model", ".jinja", ".tiktoken")
SKIP = re.compile(r".*\.safetensors\.index\.json$|^\.")
NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
MAX_FILE = 64 << 20
PREFIX = "__files__/"
MIN_COPY = 32            # shortest copy in a patch, in bytes
PATCH_SAVES = 16 << 10   # patches need a 0.7 reader: use them only if they save this much


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_name(name: str) -> str:
    if not NAME_OK.match(name) or ".." in name:
        raise ValueError(f"unsafe file name in pack: {name!r}")
    return name


def collect(model_path: str) -> dict[str, bytes]:
    """Small model files next to the weights (top level of the model directory,
    or of the directory holding a single weights file)."""
    if hasattr(model_path, "open_model"):          # gguf_import.GgufModel
        return dict(model_path.files)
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
    if hasattr(model_path, "open_model"):
        return model_path.meta["weights_name"]
    if os.path.isdir(model_path):
        names = sorted(f for f in os.listdir(model_path) if f.endswith(".safetensors"))
        name = names[0] if names else "model.safetensors"
    else:
        name = os.path.basename(model_path)
    stem = name[: -len(".safetensors")]
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)   # shards
    stem = re.sub(r"\.(fp16|bf16|fp32|non_ema)$", "", stem)  # diffusers variants
    return stem or "model"


# ------------------------------------------------------------------ patches (SPEC §4.4)

# One line of a merge list written as "a b", as the tokenizers library did before 0.20
_MERGE = re.compile(rb'^( {1,16})"((?:[^"\\ \n]|\\.)+) ((?:[^"\\ \n]|\\.)+)"(,?)$', re.M)
# Text is compared in pieces that end after a comma, a line end, or both
_PIECE = re.compile(rb"[^\n,]*(?:,\n?|\n|\Z)")


def merge_pairs(text: bytes) -> bytes:
    """The text with each merge "a b" written as ["a", "b"] over four lines, the layout
    newer tokenizers versions save."""
    return _MERGE.sub(rb'\1[\n\1  "\2",\n\1  "\3"\n\1]\4', text)


def _diff(old: bytes, new: bytes) -> tuple[list, bytes]:
    """[(new bytes, offset in old, bytes to copy from there)] and all the new bytes."""
    if not old:
        return ([(len(new), 0, 0)] if new else []), new
    a, b = _PIECE.findall(old), _PIECE.findall(new)
    start = [0]
    for piece in a:
        start.append(start[-1] + len(piece))
    first = {}
    for j in range(len(a) - 1, -1, -1):
        first[a[j]] = j
    steps, text, waiting, i, here = [], [], 0, 0, 0
    while i < len(b):
        best, size = None, 0
        for j in (here, first.get(b[i])):              # go on from the last copy, or look it up
            if j is None or j >= len(a) or a[j] != b[i]:
                continue
            n, step = 1, 1                             # grow the match in larger and larger steps
            while i + n < len(b) and j + n < len(a):
                if a[j + n:j + n + step] == b[i + n:i + n + step]:
                    n += min(step, len(a) - j - n, len(b) - i - n)
                    step *= 2
                elif step == 1:
                    break
                else:
                    step = max(1, step // 4)
            if start[j + n] - start[j] > size:
                best, size = (j, n), start[j + n] - start[j]
        if size >= MIN_COPY:
            steps.append((waiting, start[best[0]], size))
            waiting, i, here = 0, i + best[1], best[0] + best[1]
        else:
            text.append(b[i])
            waiting, i, here = waiting + len(b[i]), i + 1, here + 1
    if waiting:
        steps.append((waiting, 0, 0))
    return steps, b"".join(text)


def make_patch(old: bytes, new: bytes) -> tuple[dict, bytes]:
    """-> (metadata that apply_patch needs, patch)."""
    meta, (steps, text) = {}, _diff(old, new)
    if len(text) > 4096 and (pairs := merge_pairs(old)) != old:
        other = _diff(pairs, new)
        if len(other[1]) < len(text):
            meta, (steps, text) = {"rewrite": "merge-pairs"}, other
    raw = struct.pack("<I", len(steps)) + np.array(steps, "<u4").tobytes() + text
    return ({**meta, "size": len(new)},
            lzma.compress(raw, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE, preset=6))


def apply_patch(old: bytes, patch: bytes, meta: dict) -> bytes:
    size, rewrite = meta["size"], meta.get("rewrite")
    if type(size) is not int or not 0 <= size <= MAX_FILE or len(old) > MAX_FILE:
        raise FormatError("file patch: invalid size")
    if rewrite is not None:
        if rewrite != "merge-pairs":
            raise FormatError(f"file patch: unknown rewrite {rewrite}")
        old = merge_pairs(old)
    most = size // MIN_COPY + 1
    try:
        raw = unz(patch, 4 + 12 * most + size)
    except ValueError as e:
        raise FormatError(f"file patch: {e}") from None
    count = int.from_bytes(raw[:4], "little")
    text = 4 + 12 * count
    if len(raw) < 4 or count > most or len(raw) < text:
        raise FormatError("file patch: invalid step count")
    steps = np.frombuffer(raw, "<u4", 3 * count, 4).reshape(count, 3).astype(np.int64)
    fresh, start, copy = steps.T
    whole = copy if not count or copy[-1] or not fresh[-1] else copy[:-1]  # it may end in text
    if ((whole < MIN_COPY).any() or (start + copy > len(old)).any()
            or fresh.sum() != len(raw) - text or fresh.sum() + copy.sum() != size):
        raise FormatError("file patch: invalid steps")
    out = []
    for n, at, m in steps.tolist():
        out += raw[text:text + n], old[at:at + m]
        text += n
    return b"".join(out)
