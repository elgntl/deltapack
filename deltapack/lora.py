"""Delta packs straight from PEFT LoRA adapters (no merging, no original weights).

A LoRA adapter already is a low-rank update: for each targeted layer
    ΔW = scale · B @ A,   scale = alpha / r   (alpha / sqrt(r) with rsLoRA)
so it is stored as a `lowrank` layer with U = scale·B and V = A (fp16), exactly
the same entry `make --method lowrank` writes. Layers the adapter does not touch
are `same`. A layer whose base tensor is not 4-bit coded (raw) gets base + ΔW
materialized as a raw tensor. `modules_to_save` (whole replaced tensors) are
coded on the base grid (grid4).

Not stored exactly, so refused: DoRA, LoRA on embeddings with trainable token
indices, bias training, and adapters in .bin format.
"""
from __future__ import annotations

import json
import os
import re
import time

import numpy as np

from . import files as F
from . import methods as M
from . import pack as P
from . import quant as Q
from . import st

TOKENIZER_FILES = re.compile(
    r"^(tokenizer.*|vocab\.(json|txt)|merges\.txt|special_tokens_map\.json|added_tokens\.json|"
    r"chat_template\..*|generation_config\.json|.*\.model|.*\.tiktoken)$")


def is_adapter(path: str) -> bool:
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "adapter_config.json"))


def _pattern_value(patterns: dict, key: str, default):
    """PEFT's rank_pattern / alpha_pattern lookup: regex matched at the end of the
    module name, on a dot boundary."""
    for pat, val in patterns.items():
        if re.match(rf"(.*\.)?({pat})$", key):
            return val
    return default


def read_adapter(path: str) -> dict:
    """module name (as in the base model, e.g. model.layers.0.mlp.up_proj) ->
    {"A": [r, in], "B": [out, r], "scale": float}; plus "__save__" for modules_to_save."""
    cfg = json.load(open(os.path.join(path, "adapter_config.json")))
    if cfg.get("peft_type", "LORA") != "LORA":
        raise ValueError(f"{cfg.get('peft_type')} adapters are not supported (only LoRA)")
    for flag, what in (("use_dora", "DoRA"), ("use_qalora", "QA-LoRA")):
        if cfg.get(flag):
            raise ValueError(f"{what} adapters can't be stored exactly as a low-rank update")
    if cfg.get("bias", "none") != "none" or cfg.get("lora_bias"):
        raise ValueError("adapters that train biases are not supported")
    if cfg.get("trainable_token_indices"):
        raise ValueError("adapters with trainable token indices are not supported")
    wf = os.path.join(path, "adapter_model.safetensors")
    if not os.path.exists(wf):
        raise ValueError(f"{path}: no adapter_model.safetensors (older .bin adapters are "
                         "not supported; re-save with safetensors)")
    sf = st.SafeFile(wf)
    r0, a0 = cfg["r"], cfg["lora_alpha"]
    mods, saved = {}, {}
    for key in sf.names():
        k = re.sub(r"^base_model\.model\.", "", key)
        m = re.match(r"^(.*)\.(lora_A|lora_B|lora_embedding_A|lora_embedding_B)"
                     r"(?:\.[^.]+)?\.weight$|^(.*)\.(lora_A|lora_B|lora_embedding_A|"
                     r"lora_embedding_B)(?:\.[^.]+)?$", k)
        if m:
            mod = m.group(1) or m.group(3)
            part = m.group(2) or m.group(4)
            mods.setdefault(mod, {})[part] = st.to_f32(sf.get(key))
            continue
        m = re.match(r"^(.*)\.modules_to_save(?:\.[^.]+)?\.(.*)$", k)
        if m:
            saved[f"{m.group(1)}.{m.group(2)}"] = sf.get(key)
            continue
        raise ValueError(f"{key}: unexpected tensor in the adapter")
    out = {}
    for mod, parts in mods.items():
        emb = "lora_embedding_A" in parts
        A = parts.get("lora_embedding_A" if emb else "lora_A")
        B = parts.get("lora_embedding_B" if emb else "lora_B")
        if A is None or B is None:
            raise ValueError(f"{mod}: adapter has only half of a LoRA pair")
        r = _pattern_value(cfg.get("rank_pattern") or {}, mod, r0)
        alpha = _pattern_value(cfg.get("alpha_pattern") or {}, mod, a0)
        scale = alpha / (r ** 0.5 if cfg.get("use_rslora") else r)
        A = A.reshape(A.shape[0], -1)          # conv LoRA: [r, in·kh·kw]
        B = B.reshape(B.shape[0], -1)          # [out, r]
        if emb:          # embedding LoRA: ΔW[vocab, dim] = (B @ A)ᵀ
            A, B = B.T, A.T
        elif cfg.get("fan_in_fan_out"):  # Conv1D layers store W as [in, out]
            A, B = B.T, A.T
        out[mod + ".weight"] = {"A": A, "B": B, "scale": float(scale)}
    out["__save__"] = saved
    out["__config__"] = cfg
    return out


def _grid8(base, name, shape, f32, entries) -> dict:
    qB, sB = base.q8g(name)
    streams = Q.grid8_encode(qB, sB, f32)
    q, s = Q.grid8_apply(qB, sB, streams)
    for k, v in streams.items():
        entries[f"{name}::{k}"] = P._u8(v)
    return {"kind": "grid8", "shape": list(shape), "payload_sha256": P._stream_hash(streams),
            "sha256_out": Q.digest_q8g(shape, q, s)}


def pack_lora(base_pack, adapter_path: str, out_path: str, target_id: str = "",
              parent_id: str = "", progress=None) -> dict:
    """Write a delta pack from a LoRA adapter folder, for the base pack (or chain)
    `base_pack`."""
    base = P.Pack(base_pack) if isinstance(base_pack, str) else base_pack
    g = base.group
    ad = read_adapter(adapter_path)
    cfg, saved = ad.pop("__config__"), ad.pop("__save__")
    missing = sorted(n for n in list(ad) + list(saved) if n not in base.tensors)
    if missing:
        raise ValueError(f"the adapter changes {len(missing)} tensors the base pack doesn't "
                         f"have (e.g. {missing[0]}); was it trained on a different model?")
    entries, meta_t, counts = st.Writer(out_path), {}, {}
    names = sorted(base.tensors)
    try:
        for i, name in enumerate(names):
            if progress:
                progress(i, len(names), name)
            bm = base.tensors[name]
            shape = tuple(bm["shape"])
            if name in saved:
                t = saved[name]
                if tuple(t.shape) != shape:
                    raise ValueError(f"{name}: saved module has shape {t.shape}, base {shape}")
                f32 = st.to_f32(t).reshape(Q.mat(shape))
                if bm["kind"] == "q8g":
                    meta_t[name] = _grid8(base, name, shape, f32, entries)
                elif bm["kind"].startswith("q4g"):
                    qB, sB = base.q4g(name)
                    streams = Q.grid_encode(qB, sB, f32, g)
                    q, s = Q.grid_apply(qB, sB, streams, g)
                    for k, v in streams.items():
                        entries[f"{name}::{k}"] = P._u8(v)
                    meta_t[name] = {"kind": "grid4", "shape": list(shape),
                                    "payload_sha256": P._stream_hash(streams),
                                    "sha256_out": Q.digest_q4g(shape, q, s, g)}
                else:
                    e = P._raw_entry(name, t.dtype, shape, t.array.tobytes(), entries)
                    e["sha256_out"] = e.pop("sha256")
                    meta_t[name] = e
            elif name in ad:
                lo = ad[name]
                m, n = Q.mat(shape)
                if lo["B"].shape[0] != m or lo["A"].shape[1] != n:
                    raise ValueError(f"{name}: adapter is {lo['B'].shape[0]}×{lo['A'].shape[1]},"
                                     f" base is {m}×{n}")
                U = (lo["B"] * lo["scale"]).astype(np.float16)
                V = lo["A"].astype(np.float16)
                if not (np.isfinite(U).all() and np.isfinite(V).all()):
                    raise ValueError(f"{name}: adapter values overflow fp16")
                if bm["kind"] == "q8g":   # 8-bit output layer: merge, then code on its grid
                    w = base.tensor_f32(name).reshape(m, n) + \
                        U.astype(np.float32) @ V.astype(np.float32)
                    meta_t[name] = _grid8(base, name, shape, w, entries)
                elif bm["kind"].startswith("q4g"):
                    if len(P.layers_of(bm)) >= P.MAX_LAYERS:
                        raise ValueError(f"{name}: parent already has {P.MAX_LAYERS} layers")
                    streams = {"U": U.astype("<f2").tobytes(), "V": V.astype("<f2").tobytes()}
                    dmeta = {"rank": int(U.shape[1])}
                    for k, v in streams.items():
                        entries[f"{name}::d::{k}"] = P._u8(v)
                    meta_t[name] = {"kind": "lowrank", "shape": list(shape), "delta_meta": dmeta,
                                    "streams": sorted(streams),
                                    "payload_sha256": P._stream_hash(streams),
                                    "sha256_out": M.digest_unmerged("lowrank", bm["sha256"],
                                                                    streams, dmeta)}
                else:  # raw base tensor: write base + ΔW in its own dtype
                    w = base.tensor_f32(name).reshape(m, n) + \
                        U.astype(np.float32) @ V.astype(np.float32)
                    dt = bm["dtype"]
                    data = (_to_bf16(w) if dt == "BF16" else
                            np.ascontiguousarray(w, st._NP[dt]).tobytes())
                    e = P._raw_entry(name, dt, shape, data, entries)
                    e["sha256_out"] = e.pop("sha256")
                    meta_t[name] = e
            else:
                meta_t[name] = {"kind": "same", "sha256_out": bm["sha256"]}
            k = meta_t[name]["kind"]
            counts[k] = counts.get(k, 0) + 1

        files_meta, files_out = {}, {}
        new_files = {f: b for f, b in F.collect(adapter_path).items() if TOKENIZER_FILES.match(f)}
        for fname, h in getattr(base, "files", {}).items():
            files_meta[fname] = {"kind": "same", "sha256": h}
            files_out[fname] = h
        for fname, b in sorted(new_files.items()):
            h = F.sha(b)
            if files_out.get(fname) == h:
                continue
            entries[F.PREFIX + fname] = P._u8(b)
            files_meta[fname] = {"kind": "new", "sha256": h}
            files_out[fname] = h
        out_digests = {n: mm["sha256_out"] for n, mm in meta_t.items()}
        meta = {"format": P.MDP, "base_root_sha256": base.root, "group_size": g,
                "target_id": target_id, "parent_id": parent_id, "method": "lora",
                "options": json.dumps({"lora_r": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha"),
                                       "adapter_base": cfg.get("base_model_name_or_path", "")}),
                "kinds": json.dumps(counts),
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "tensors": json.dumps(meta_t, sort_keys=True),
                "root_sha256_out": P.root_hash(out_digests),
                "files": json.dumps(files_meta, sort_keys=True),
                "files_root_out": P.root_hash(files_out),
                **{k: base.meta[k] for k in ("weights_name", "source_dtype") if k in base.meta}}
        entries.close(meta)
    except BaseException:
        entries.abort()
        raise
    return meta


def _to_bf16(x: np.ndarray) -> bytes:
    from .hfout import f32_to_bf16
    return f32_to_bf16(x).tobytes()
