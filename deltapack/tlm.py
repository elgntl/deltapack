"""Torch helpers (optional dependency): build a HF causal LM from our tensors,
calibration text, per-linear activation statistics H = XᵀX, KL scoring.

Only the *encoder* (calibration) and evals use torch; decoding packs never does.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

from . import pack as P
from . import st, status

CALIB_ROWS = (0, 2000)        # UltraChat test_gen rows used for calibration
EVAL_ROWS = (20000, 28304)    # disjoint rows used for evaluation


def _torch():
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return torch


# ------------------------------------------------------------------ models

def build_model(cfg_dir):
    from transformers import AutoConfig, AutoModelForCausalLM
    torch = _torch()
    cfg = AutoConfig.from_pretrained(cfg_dir)
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()


def set_weights(model, tensors: dict):
    torch = _torch()
    sd = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in tensors.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]  # tied embeddings
    if missing or unexpected:
        raise RuntimeError(f"weights mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")


def weights_from_safetensors(path) -> dict:
    mdl = st.open_model(path)
    return {n: st.to_f32(mdl[n].get(n)) for n in mdl}


def weights_from_pack(pack) -> dict:
    """fp32 weights of an .mbp path or a pack view (Pack, Applied, open_chain(...))."""
    p = P.Pack(pack) if isinstance(pack, str) else pack
    return {n: p.tensor_f32(n) for n in p.tensors}


def load(cfg_dir, weights_path):
    """Model from a safetensors model dir/file or a .mbp pack."""
    model = build_model(cfg_dir)
    w = weights_from_pack(weights_path) if weights_path.endswith(".mbp") \
        else weights_from_safetensors(weights_path)
    set_weights(model, w)
    return model


# -------------------------------------------------------------------- text

def _ids(r):
    """apply_chat_template returns a list (transformers 4) or a BatchEncoding (5)."""
    return list(r["input_ids"]) if hasattr(r, "keys") else list(r)


def chat_tokens(tok_dir, parquet, rows=CALIB_ROWS, seqs=32, length=512, seed=0):
    """Chat-templated UltraChat conversations (dataset replies), packed into
    `seqs` sequences of `length` tokens."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    torch = _torch()
    tok = AutoTokenizer.from_pretrained(tok_dir)
    msgs = pq.read_table(parquet).column("messages").to_pylist()[rows[0]:rows[1]]
    order = np.random.default_rng(seed).permutation(len(msgs))
    ids, need = [], seqs * length
    for i in order:
        ids += _ids(tok.apply_chat_template(msgs[i][:2], tokenize=True))
        if len(ids) >= need:
            break
    if len(ids) < need:
        raise ValueError("not enough calibration text")
    return torch.tensor(ids[:need]).view(seqs, length)


def chat_prompts(tok_dir, parquet, n=16, rows=EVAL_ROWS, max_prompt=256, seed=1):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir)
    prompts = pq.read_table(parquet).column("prompt").to_pylist()[rows[0]:rows[1]]
    order = np.random.default_rng(seed).permutation(len(prompts))
    out = []
    for i in order:
        ids = _ids(tok.apply_chat_template([{"role": "user", "content": prompts[i]}],
                                           tokenize=True, add_generation_prompt=True))
        if len(ids) <= max_prompt:
            out.append(ids)
        if len(out) == n:
            break
    return out


def generate_reference(model, prompts, new_tokens=192):
    """Greedy responses of the reference model: the eval text for chat KL."""
    torch = _torch()
    seqs = []
    with torch.no_grad():
        for p in prompts:
            x = torch.tensor([p])
            y = model.generate(x, max_new_tokens=new_tokens, do_sample=False,
                               pad_token_id=model.config.eos_token_id)
            seqs.append(y[0])
    return seqs


# -------------------------------------------------------------- statistics

def collect_hessians(model, tokens, skip=("lm_head",), progress=None) -> dict:
    """H = XᵀX / N for the input X of every nn.Linear, keyed by weight name."""
    torch = _torch()
    hs, counts, hooks = {}, {}, []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and not any(s in name for s in skip):
            key = name + ".weight"

            def hook(m, inp, key=key):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                hs[key] = hs.get(key, 0) + (x.T @ x).double()  # fp32 matmul, fp64 sum
                counts[key] = counts.get(key, 0) + x.shape[0]
            hooks.append(mod.register_forward_pre_hook(hook))
    try:
        move = status.step(progress, "Running the model on the text", len(tokens))
        with torch.no_grad():
            for i, row in enumerate(tokens):
                model(row[None])
                move(i + 1, f"text {i + 1} of {len(tokens)}")
    finally:
        for h in hooks:
            h.remove()
    return {k: (hs[k] / counts[k]).float().numpy() for k in hs}


def save_hessians(path, hs: dict, info: dict):
    np.savez(path, __info__=np.frombuffer(repr(sorted(info.items())).encode(), np.uint8), **hs)


def load_hessians(path):
    """Lazy mapping name -> H (reads one layer at a time; files are GBs)."""
    return np.load(path)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ scoring

def logprobs(model, seqs):
    torch = _torch()
    with torch.no_grad():
        return [torch.log_softmax(model(s[None]).logits[0].float(), -1).to(torch.float16)
                for s in seqs]


def score(model, seqs, ref, start=None):
    """KL(ref || model), top-1 agreement, perplexity over positions ≥ start[i]."""
    torch = _torch()
    kl, agree, nll, n, n_nll = 0.0, 0, 0.0, 0, 0
    with torch.no_grad():
        for i, (s, r) in enumerate(zip(seqs, ref)):
            a = start[i] if start else 0
            lp = torch.log_softmax(model(s[None]).logits[0].float(), -1)[a:]
            r32 = r.float()[a:]
            kl += float((r32.exp() * (r32 - lp)).sum())
            agree += int((lp.argmax(-1) == r32.argmax(-1)).sum())
            tgt = s[a + 1:]
            nll -= float(lp[:-1].gather(-1, tgt[:, None]).sum())
            n += lp.shape[0]
            n_nll += tgt.numel()
    return {"kl": kl / n, "top1_agree": agree / n, "ppl": float(np.exp(nll / max(n_nll, 1)))}
