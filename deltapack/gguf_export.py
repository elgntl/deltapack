"""Export packs to GGUF for llama.cpp, Ollama and other GGUF runners.

- 8-bit tensors (q8g, the output layer) become Q8_0, also copied exactly.
- 4-bit tensors (q4g, any group that is a multiple of 32) become Q4_0 with no
  requantizing: each group is group/32 Q4_0 blocks with the same fp16 scale, and
  the 4-bit codes are copied (Q4_0 stores q+8 as a nibble, as q4g does).
- Tensors a delta changes with layers on top (lowrank, sign1) are, by default,
  merged and stored as Q8_0, so the result is one file that runs anywhere. (Back
  to 4 bits, most of a small change would round away on the base's own grid.)
  With lora=True, low-rank layers instead go exactly into a separate GGUF LoRA
  adapter (`*.lora.gguf`) for llama.cpp's --lora; stacked layers are concatenated.
  (Ollama no longer loads LoRA adapters, so it needs the merged file.)
- Other tensors (norms, biases) are written as F32.

Model settings and the tokenizer come from llama.cpp's own converter, run on the
pack's config and tokenizer files in vocab-only mode, so they match what
llama.cpp expects. The converter is downloaded once (pinned version) unless a
llama.cpp checkout is given.
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

import numpy as np

from . import pack as P
from . import quant as Q

LLAMA_CPP_PIN = "de66854b32405bd7a174e32a4b7f6782cc960ed9"
SUPPORTED = {"llama", "qwen2", "qwen3"}      # architectures checked end to end
PERMUTE_QK = {"llama"}                        # llama.cpp reorders q/k rows for these


def _cache_dir() -> str:
    base = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    return os.path.join(base, "deltapack", f"llama.cpp-{LLAMA_CPP_PIN[:12]}")


def llama_cpp_dir(path: str | None = None, log=None) -> str:
    """A llama.cpp source tree with convert_hf_to_gguf.py: the given one, the
    DELTAPACK_LLAMA_CPP env var, or a pinned copy downloaded to the cache."""
    path = path or os.environ.get("DELTAPACK_LLAMA_CPP")
    if path:
        if not os.path.exists(os.path.join(path, "convert_hf_to_gguf.py")):
            raise ValueError(f"{path}: not a llama.cpp checkout (no convert_hf_to_gguf.py)")
        return path
    d = _cache_dir()
    if os.path.exists(os.path.join(d, "convert_hf_to_gguf.py")):
        return d
    if log:
        log("downloading llama.cpp's GGUF converter (once)")
    url = f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMA_CPP_PIN}"
    data = urllib.request.urlopen(url, timeout=300).read()
    keep = ("convert_hf_to_gguf.py", "conversion/", "gguf-py/")
    tmp = d + ".partial"
    os.makedirs(tmp, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf.getmembers():
            rel = m.name.split("/", 1)[1] if "/" in m.name else ""
            if not rel.startswith(keep) or not (m.isfile() or m.isdir()):
                continue
            if ".." in rel.split("/") or rel.startswith("/"):
                continue
            target = os.path.join(tmp, rel)
            if m.isdir():
                os.makedirs(target, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "wb") as f:
                    f.write(tf.extractfile(m).read())
    os.replace(tmp, d)
    return d


def _gguf(llama_dir: str):
    sys.path.insert(0, os.path.join(llama_dir, "gguf-py"))
    try:
        import gguf
    finally:
        sys.path.pop(0)
    return gguf


def _vocab_gguf(view, llama_dir: str, tmp: str, name: str) -> str:
    # the converter names the model after this folder (general.name)
    meta = os.path.join(tmp, re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-") or "model")
    os.makedirs(meta)
    for n in view.files:
        with open(os.path.join(meta, n), "wb") as f:
            f.write(view.file_bytes(n))
    if "config.json" not in view.files:
        raise ValueError("this pack has no config.json; remake it with `deltapack base`")
    out = os.path.join(tmp, "vocab.gguf")
    r = subprocess.run([sys.executable, os.path.join(llama_dir, "convert_hf_to_gguf.py"),
                        meta, "--vocab-only", "--outfile", out],
                       capture_output=True, text=True)
    if r.returncode != 0:
        if "ModuleNotFoundError" in r.stderr:
            missing = re.findall(r"No module named '([^']+)'", r.stderr)
            raise ValueError(f"llama.cpp's converter needs {', '.join(missing) or 'more packages'}"
                             ': pip install "deltapack[gguf]"')
        tail = "\n".join(r.stderr.strip().splitlines()[-4:])
        raise ValueError(f"llama.cpp's converter failed on this model's files:\n{tail}")
    return out


def q4_0_blocks(q: np.ndarray, s: np.ndarray, group: int) -> np.ndarray:
    """q4g codes [m, n] and scales [m, n/group] -> Q4_0 bytes [m, n/32·18]."""
    m, n = q.shape
    nb = n // 32
    d = np.repeat(np.asarray(s, "<f2").reshape(m, -1), group // 32, axis=1)   # [m, nb]
    x = (q.astype(np.int16) + 8).astype(np.uint8).reshape(m, nb, 32)
    blk = np.empty((m, nb, 18), np.uint8)
    blk[:, :, :2] = np.ascontiguousarray(d).view(np.uint8).reshape(m, nb, 2)
    blk[:, :, 2:] = x[:, :, :16] | (x[:, :, 16:] << 4)
    return blk.reshape(m, nb * 18)


def q8_0_blocks(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """q8g codes [m, n] and scales [m, n/32] -> Q8_0 bytes [m, n/32·34]."""
    m, n = q.shape
    nb = n // 32
    blk = np.empty((m, nb, 34), np.uint8)
    blk[:, :, :2] = np.ascontiguousarray(np.asarray(s, "<f2").reshape(m, nb)).view(np.uint8).reshape(m, nb, 2)
    blk[:, :, 2:] = np.ascontiguousarray(q, np.int8).reshape(m, nb, 32).view(np.uint8)
    return blk.reshape(m, nb * 34)


def _qk_perm(rows: int, n_head: int) -> np.ndarray:
    """Row order llama.cpp's converter uses for llama q/k weights."""
    idx = np.arange(rows)
    return idx.reshape(n_head, 2, rows // n_head // 2).swapaxes(1, 2).reshape(rows)


def export(view, out_path: str, adapter_path: str | None = None, lora: bool = False,
           adapter_only: bool = False, llama_cpp: str | None = None, progress=None,
           log=None) -> dict:
    """Write `view` (a base pack, or base + deltas) as GGUF. Returns a summary."""
    if view.group % 32:
        raise ValueError(f"group size {view.group} is not a multiple of 32 (Q4_0's block)")
    lora = lora or adapter_only
    if adapter_only:
        if not isinstance(view, P.Applied):
            raise ValueError("--adapter-only needs at least one delta")
        bad = adapter_blockers(view)
        if bad:
            raise ValueError(f"{len(bad)} tensors (e.g. {bad[0]}) change in ways a LoRA adapter "
                             "can't hold; export the full model instead (drop --adapter-only)")
    llama_dir = llama_cpp_dir(llama_cpp, log)
    gguf = _gguf(llama_dir)
    with tempfile.TemporaryDirectory(prefix="deltapack-gguf-") as tmp:
        name = os.path.basename(out_path)
        for ext in (".gguf", ".lora"):
            name = name[: -len(ext)] if name.endswith(ext) else name
        vocab = gguf.GGUFReader(_vocab_gguf(view, llama_dir, tmp, name))
        arch = vocab.fields["general.architecture"].contents()
        if arch not in SUPPORTED:
            raise ValueError(f"GGUF export supports {', '.join(sorted(SUPPORTED))} models so far; "
                             f"this one is {arch}")
        cfg = json.loads(view.file_bytes("config.json"))
        n_head = cfg["num_attention_heads"]
        n_kv = cfg.get("num_key_value_heads", n_head)
        n_block = cfg["num_hidden_layers"]
        arch_enum = next(k for k, v in gguf.MODEL_ARCH_NAMES.items() if v == arch)
        names = gguf.get_tensor_name_map(arch_enum, n_block)

        def gname(n):
            g = names.get_name(n, try_suffixes=(".weight", ".bias"))
            if g is None:
                raise ValueError(f"{n}: no GGUF name for this tensor")
            return g

        def perm_for(n, rows):
            if arch in PERMUTE_QK:
                if n.endswith("self_attn.q_proj.weight"):
                    return _qk_perm(rows, n_head)
                if n.endswith("self_attn.k_proj.weight"):
                    return _qk_perm(rows, n_kv)
            return None

        main, adapter, notes = [], [], []
        tensor_names = sorted(view.tensors)
        for i, n in enumerate(tensor_names):
            if progress:
                progress(i, len(tensor_names), n)
            e = view.tensors[n]
            g = gname(n)
            shape = tuple(e["shape"])
            if e["kind"] == "raw":
                if adapter_only:
                    continue
                arr = view.tensor_f32(n).reshape(shape)
                main.append((g, np.ascontiguousarray(arr, np.float32), None))
                continue
            m, k = Q.mat(shape)
            if e["kind"] == "q8g":
                if adapter_only:
                    continue
                q, s = view.q8g(n)
                perm = perm_for(n, m)
                if perm is not None:
                    q, s = q[perm], s[perm]
                main.append((g, q8_0_blocks(q, s), gguf.GGMLQuantizationType.Q8_0))
                continue
            q, s = view.q4g(n)
            q = q.reshape(m, k)
            s = np.asarray(s).reshape(m, -1)
            layers = view.layers(n)
            perm = perm_for(n, m)
            if perm is not None:
                q, s = q[perm], s[perm]
            exact = not layers or (lora and not g.startswith("token_embd") and
                                   all(kind == "lowrank" for kind, _, _ in layers))
            if not exact:
                notes.append(n)
                if adapter_only:
                    continue
                w = view.tensor_f32(n).reshape(m, k)
                if perm is not None:
                    w = w[perm]
                # 8-bit, not 4-bit: on a group-32 base, requantizing to 4 bits finds the
                # base's own grid and rounds most of a small change away (SPEC §4.5)
                main.append((g, gguf.quants.quantize(np.ascontiguousarray(w, np.float32),
                                                     gguf.GGMLQuantizationType.Q8_0),
                             gguf.GGMLQuantizationType.Q8_0))
                continue
            if not adapter_only:
                main.append((g, q4_0_blocks(q, s, view.group), gguf.GGMLQuantizationType.Q4_0))
            if layers:
                U = np.concatenate([np.frombuffer(st["U"], "<f2").reshape(m, -1)
                                    for _, st, _ in layers], axis=1)
                V = np.concatenate([np.frombuffer(st["V"], "<f2").reshape(-1, k)
                                    for _, st, _ in layers], axis=0)
                if perm is not None:
                    U = U[perm]
                adapter.append((g + ".lora_a", np.ascontiguousarray(V, np.float16)))
                adapter.append((g + ".lora_b", np.ascontiguousarray(U, np.float16)))

        def copy_kv(w, skip_tokenizer=False):
            for key, field in vocab.fields.items():
                if key.startswith("GGUF.") or key in ("general.architecture", "general.file_type"):
                    continue
                if skip_tokenizer and key.startswith("tokenizer."):
                    continue
                vt = field.types[0]
                sub_t = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
                w.add_key_value(key, field.contents(), vt, sub_type=sub_t)

        if adapter_only and notes:
            raise ValueError(f"{notes[0]}: this low-rank layer can't go in a llama.cpp adapter; "
                             "export the full model instead (drop --adapter-only)")
        summary = {"arch": arch, "tensors": len(tensor_names), "merged": notes,
                   "adapter_tensors": len(adapter) // 2, "main": None, "adapter": None}
        if not adapter_only:
            w = gguf.GGUFWriter(out_path, arch)
            copy_kv(w)
            if "general.size_label" not in vocab.fields:   # vocab-only runs can't count weights
                n_params = sum(int(np.prod(view.tensors[n]["shape"])) for n in tensor_names)
                w.add_size_label(gguf.size_label(n_params, 0, 0, 0))
            w.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_0)
            for g, data, qt in main:
                w.add_tensor(g, data, raw_dtype=qt) if qt is not None else w.add_tensor(g, data)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            summary["main"] = out_path
        if adapter:
            ap = adapter_path or (out_path[: -len(".gguf")] if out_path.endswith(".gguf")
                                  else out_path) + ".lora.gguf"
            w = gguf.GGUFWriter(ap, arch)
            w.add_type(gguf.GGUFType.ADAPTER)
            w.add_string(gguf.Keys.Adapter.TYPE, "lora")
            w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 0.0)   # 0: scale 1, U already scaled
            for g, data in adapter:
                w.add_tensor(g, data)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            summary["adapter"] = ap
        return summary


def modelfile(main: str) -> str:
    return f"FROM ./{os.path.basename(main)}\n"


def adapter_blockers(view) -> list[str]:
    """Tensors a chain changes in ways a LoRA adapter can't hold (new 4-bit codes,
    raw changes, sign1 layers, added or deleted tensors)."""
    out = []
    v = view
    while isinstance(v, P.Applied):
        out += [n for n, t in v.dtensors.items() if t["kind"] not in ("same", "lowrank")]
        v = v.parent
    return sorted(set(out))


def changed_files(view) -> list[str]:
    out = []
    v = view
    while isinstance(v, P.Applied):
        out += [n for n, f in v.dfiles.items() if f["kind"] != "same"]
        v = v.parent
    return sorted(set(out))
