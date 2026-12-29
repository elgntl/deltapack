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
from . import status

LLAMA_CPP_PIN = "de66854b32405bd7a174e32a4b7f6782cc960ed9"
# architectures checked end to end against llama.cpp's converter (tests/test_gguf.py);
# Mistral models convert as "llama"
SUPPORTED = {"llama", "qwen2", "qwen3", "gemma", "gemma2", "gemma3", "phi3"}
PERMUTE_QK = {"llama"}                        # llama.cpp reorders q/k rows for these
NORM_PLUS_ONE = {"gemma", "gemma2", "gemma3"}  # llama.cpp stores Gemma norms as 1 + w
DROP = {"gemma": {"lm_head.weight"}, "gemma2": {"lm_head.weight"}}  # tied: not stored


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


def q8_0_quantize(gguf, w: np.ndarray) -> np.ndarray:
    """fp32 [m, n], n a multiple of 32 -> Q8_0 bytes, by gguf's own code: a piece as one long
    row, as it takes 16 rows at a time otherwise, which is mostly Python."""
    out = np.empty((w.shape[0], w.shape[1] // 32 * 34), np.uint8)

    def one(p):
        out[p] = gguf.quants.quantize(w[p].reshape(-1), gguf.GGMLQuantizationType.Q8_0
                                      ).reshape(-1, out.shape[1])

    Q.each(one, Q.pieces(w.shape))
    return out


def _q6_k_scales(x: np.ndarray) -> np.ndarray:
    """ggml's make_qx_quants(16, 32, x, rmse_type=1) for sub-blocks x [B, 16]: the
    least-squares scale over 19 trial grids (weights x²), first best wins."""
    amax_i = np.argmax(np.abs(x), axis=1)
    mx = x[np.arange(len(x)), amax_i][:, None]                # signed largest value
    ok = np.abs(mx[:, 0]) >= 1e-15
    mx = np.where(ok[:, None], mx, 1)
    w = x * x
    best_s = np.zeros(len(x), np.float32)
    best_v = np.full(len(x), -np.inf, np.float32)
    for step in [0] + [i for i in range(-9, 10) if i]:
        iscale = -(np.float32(32) + np.float32(0.1) * step) / mx
        lv = np.clip(np.rint(iscale * x), -32, 31)
        slx = (w * x * lv).sum(axis=1)
        sl2 = (w * lv * lv).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sc = np.where(sl2 > 0, slx / sl2, 0).astype(np.float32)
            v = np.where(sl2 > 0, slx * slx / sl2, -np.inf)
        if step == 0:
            best_s, best_v = sc, np.where(sl2 > 0, v, 0)
        else:
            better = v > best_v
            best_s, best_v = np.where(better, sc, best_s), np.where(better, v, best_v)
    return np.where(ok, best_s, 0).astype(np.float32)


def q6_k_quantize(w: np.ndarray) -> np.ndarray:
    """fp32 [m, n], n a multiple of 256 -> GGML Q6_K bytes [m, n/256·210], as ggml's
    quantize_row_q6_K_ref: 6-bit codes in 16-weight sub-blocks with int8 scales
    under one fp16 scale per 256 (6.5625 bits per weight)."""
    m, n = w.shape
    if n % 256:
        raise ValueError(f"Q6_K needs rows of a multiple of 256 values, not {n}")
    out = np.empty((m, n // 256 * 210), np.uint8)

    def one(p):
        x = np.ascontiguousarray(w[p], np.float32).reshape(-1, 256)
        nb = len(x)
        sub = _q6_k_scales(x.reshape(-1, 16)).reshape(nb, 16)
        big = np.argmax(np.abs(sub), axis=1)
        max_scale = sub[np.arange(nb), big]
        zero = np.abs(max_scale) < 1e-15
        iscale = np.where(zero, 0, -128 / np.where(zero, 1, max_scale)).astype(np.float32)
        with np.errstate(divide="ignore"):
            d = np.where(zero, 0, 1 / np.where(zero, 1, iscale)).astype(np.float16)
        sc = np.minimum(127, np.rint(iscale[:, None] * sub)).astype(np.int8)
        dl = d.astype(np.float32)[:, None] * sc.astype(np.float32)           # [nb, 16]
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.rint(x.reshape(nb, 16, 16) / dl[..., None])
        q = np.where(dl[..., None] != 0, np.clip(q, -32, 31), 0)
        L = (q + 32).astype(np.uint8).reshape(nb, 2, 4, 32)                  # [half, quarter, l]
        ql = np.empty((nb, 2, 64), np.uint8)
        ql[:, :, :32] = (L[:, :, 0] & 15) | ((L[:, :, 2] & 15) << 4)
        ql[:, :, 32:] = (L[:, :, 1] & 15) | ((L[:, :, 3] & 15) << 4)
        qh = ((L[:, :, 0] >> 4) | ((L[:, :, 1] >> 4) << 2) | ((L[:, :, 2] >> 4) << 4)
              | ((L[:, :, 3] >> 4) << 6))
        blk = np.concatenate([ql.reshape(nb, 128), qh.reshape(nb, 64), sc.view(np.uint8),
                              d.reshape(nb, 1).view(np.uint8)], axis=1)
        out[p] = blk.reshape(-1, n // 256 * 210)

    Q.each(one, Q.pieces(w.shape))
    return out


def _qk_perm(rows: int, n_head: int) -> np.ndarray:
    """Row order llama.cpp's converter uses for llama q/k weights."""
    idx = np.arange(rows)
    return idx.reshape(n_head, 2, rows // n_head // 2).swapaxes(1, 2).reshape(rows)


MERGE_TYPES = ("q8_0", "q6_k")


def export(view, out_path: str, adapter_path: str | None = None, lora: bool = False,
           adapter_only: bool = False, llama_cpp: str | None = None, progress=None,
           log=None, merge_type: str = "q8_0") -> dict:
    """Write `view` (a base pack, or base + deltas) as GGUF. Returns a summary.
    merge_type: how merged tensors are stored, "q8_0" or "q6_k" (Q6_K where rows
    are a multiple of 256 values, Q8_0 elsewhere)."""
    if merge_type not in MERGE_TYPES:
        raise ValueError(f"merge type must be one of {', '.join(MERGE_TYPES)}")
    if view.group % 32:
        raise ValueError(f"group size {view.group} is not a multiple of 32 (Q4_0's block)")
    lora = lora or adapter_only
    if adapter_only:
        if not hasattr(view, "dtensors"):
            raise ValueError("--adapter-only needs at least one delta")
        bad = adapter_blockers(view)
        if bad:
            raise ValueError(f"{len(bad)} tensors (e.g. {bad[0]}) change in ways a LoRA adapter "
                             "can't hold; export the full model instead (drop --adapter-only)")
    status.step(progress, "Preparing the settings and tokenizer")
    llama_dir = llama_cpp_dir(llama_cpp, log)
    gguf = _gguf(llama_dir)
    with tempfile.TemporaryDirectory(prefix="deltapack-gguf-") as tmp:
        name = os.path.basename(out_path)
        for ext in (".gguf", ".lora"):
            name = name[: -len(ext)] if name.endswith(ext) else name
        from .gguf_import import _header         # gguf.GGUFReader takes seconds for a tokenizer
        types = {}
        vocab, _ = _header(_vocab_gguf(view, llama_dir, tmp, name), gguf, types)
        arch = vocab["general.architecture"]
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

        n_vocab = _gemma3_vocab(view) if arch == "gemma3" else None

        def perm_for(n, rows):
            """Rows to take, in llama.cpp's order (None: all, as stored)."""
            if arch in PERMUTE_QK:
                if n.endswith(("self_attn.q_proj.weight", "self_attn.q_proj.bias")):
                    return _qk_perm(rows, n_head)
                if n.endswith(("self_attn.k_proj.weight", "self_attn.k_proj.bias")):
                    return _qk_perm(rows, n_kv)
            if n_vocab is not None and n.endswith("embed_tokens.weight") and rows > n_vocab:
                return np.arange(n_vocab)     # llama.cpp drops Gemma 3's padding rows
            return None

        def merged(w):
            """A merged fp32 matrix as (bytes, type). Not 4-bit: on a group-32 base,
            requantizing to 4 bits finds the base's own grid and rounds most of a
            small change away (SPEC §4.5)."""
            w = np.ascontiguousarray(w, np.float32)
            if merge_type == "q6_k" and w.shape[1] % 256 == 0:
                return q6_k_quantize(w), gguf.GGMLQuantizationType.Q6_K
            return q8_0_quantize(gguf, w), gguf.GGMLQuantizationType.Q8_0

        tensor_names = sorted(view.tensors)

        def one(n, _):
            """What one tensor adds to the file, to the adapter and to the notes."""
            main, adapter, notes = out = [], [], []
            e = view.tensors[n]
            if n in DROP.get(arch, ()):
                return out
            g = gname(n)
            shape = tuple(e["shape"])
            if e["kind"] == "raw":
                if adapter_only:
                    return out
                if e.get("merged") and len(shape) >= 2 and Q.mat(shape)[1] % 32 == 0:
                    notes.append(n)          # blended by --strength: 8-bit, as merges are
                    w = view.tensor_f32(n).reshape(Q.mat(shape))
                    perm = perm_for(n, w.shape[0])
                    if perm is not None:
                        w = w[perm]
                    main.append((g, *merged(w)))
                    return out
                arr = view.tensor_f32(n).reshape(shape)
                if arch in NORM_PLUS_ONE and n.endswith("norm.weight"):
                    arr = arr + np.float32(1)
                perm = perm_for(n, shape[0]) if arr.ndim >= 1 else None
                if perm is not None:
                    arr = arr[perm]
                main.append((g, np.ascontiguousarray(arr, np.float32), None))
                return out
            m, k = Q.mat(shape)
            if e["kind"] == "q8g":
                if adapter_only:
                    return out
                q, s = view.q8g(n)
                perm = perm_for(n, m)
                if perm is not None:
                    q, s = q[perm], s[perm]
                main.append((g, q8_0_blocks(q, s), gguf.GGMLQuantizationType.Q8_0))
                return out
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
                    return out
                w = view.tensor_f32(n).reshape(m, k)
                if perm is not None:
                    w = w[perm]
                main.append((g, *merged(w)))
                return out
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
            return out

        parts = P.for_each(tensor_names, one, {}, progress, "Converting the weights",
                           P._sizes(tensor_names, tensors=view.tensors), cost=8).values()
        main, adapter, notes = ([x for part in parts for x in part[i]] for i in range(3))

        def copy_kv(w, skip_tokenizer=False):
            for key, val in vocab.items():
                if key in ("general.architecture", "general.file_type"):
                    continue
                if skip_tokenizer and key.startswith("tokenizer."):
                    continue
                vt, sub_t = (None if t is None else gguf.GGUFValueType(t) for t in types[key])
                w.add_key_value(key, val, vt, sub_type=sub_t)

        extra_kv = {}
        if arch == "phi3" and not adapter_only:
            t, extra_kv = _phi3_rope(cfg, arch, vocab, gguf)
            main += t

        if adapter_only and notes:
            raise ValueError(f"{notes[0]}: this low-rank layer can't go in a llama.cpp adapter; "
                             "export the full model instead (drop --adapter-only)")
        summary = {"arch": arch, "tensors": len(tensor_names), "merged": notes,
                   "adapter_tensors": len(adapter) // 2, "main": None, "adapter": None}
        status.step(progress, "Saving")
        if not adapter_only:
            w = gguf.GGUFWriter(out_path, arch)
            copy_kv(w)
            if "general.size_label" not in vocab:   # vocab-only runs can't count weights
                n_params = sum(int(np.prod(view.tensors[n]["shape"])) for n in tensor_names)
                w.add_size_label(gguf.size_label(n_params, 0, 0, 0))
            for key, (val, vt) in extra_kv.items():
                w.add_key_value(key, val, vt)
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


def _gemma3_vocab(view) -> int | None:
    """Rows llama.cpp's converter keeps of Gemma 3's token embedding."""
    if "tokenizer.model" in view.files:
        return None                     # sentencepiece: padded to vocab_size, nothing dropped
    if "tokenizer.json" not in view.files:
        return None
    tj = json.loads(view.file_bytes("tokenizer.json"))
    return len(tj["model"]["vocab"]) + len(tj.get("added_tokens", []))


def _phi3_rope(cfg, arch, vocab, gguf):
    """Phi-3 long-context models: the rope factor tensors and attention factor that
    llama.cpp's converter adds (it computes them from config.json)."""
    import math
    rp = dict(cfg.get("rope_scaling") or cfg.get("rope_parameters") or {})
    long_f, short_f = rp.get("long_factor"), rp.get("short_factor")
    if not long_f:
        return [], {}
    n_embd, n_head = cfg["hidden_size"], cfg["num_attention_heads"]
    max_pos = cfg.get("n_positions") or cfg["max_position_embeddings"]
    orig = rp.get("original_max_position_embeddings") or cfg["original_max_position_embeddings"]
    rope_dims = int(rp.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0))
                    * n_embd) // n_head
    if short_f is None or len(long_f) != len(short_f) or len(long_f) != rope_dims / 2:
        raise ValueError("config.json: rope long/short factors have the wrong length")
    scale = max_pos / orig
    kind = (rp.get("rope_type") or rp.get("type") or "").lower()
    if kind in ("su", "longrope"):
        attn = math.sqrt(1 + math.log(scale) / math.log(orig)) if scale > 1.0 else 1.0
    elif kind == "yarn":
        attn = 0.1 * math.log(scale) + 1.0 if scale > 1.0 else 1.0
    else:
        raise ValueError(f"rope scaling type {kind!r} is not supported")
    T = gguf.MODEL_TENSOR
    tensors = [(gguf.TENSOR_NAMES[t] + ".weight", np.asarray(f, np.float32), None)
               for t, f in ((T.ROPE_FACTORS_LONG, long_f), (T.ROPE_FACTORS_SHORT, short_f))]
    key = gguf.Keys.Rope.SCALING_ATTN_FACTOR.format(arch=arch)
    kv = {} if key in vocab else {key: (attn, gguf.GGUFValueType.FLOAT32)}
    return tensors, kv


def modelfile(main: str) -> str:
    return f"FROM ./{os.path.basename(main)}\n"


def adapter_blockers(view) -> list[str]:
    """Tensors a chain changes in ways a LoRA adapter can't hold (new 4-bit codes,
    raw changes, sign1 layers, added or deleted tensors)."""
    out = []
    v = view
    while hasattr(v, "dtensors"):
        out += [n for n, t in v.dtensors.items() if t["kind"] not in ("same", "lowrank")]
        v = v.parent
    return sorted(set(out))


def changed_files(view) -> list[str]:
    out = []
    v = view
    while hasattr(v, "dtensors"):
        out += [n for n, f in v.dfiles.items() if f["kind"] != "same"]
        v = v.parent
    return sorted(set(out))
