"""Behaviour fingerprint and pack-time quality gate (SPEC D6, §5). Needs torch.

Fingerprint: top-5 next-token IDs at every position of 3 fixed prompts,
computed on the *delivered* model (base pack + delta). It is compared with a
tolerance, never hashed, because logits are not bit-reproducible across
machines. It catches a wrong runtime, wrong base, or broken kernels.
"""
from __future__ import annotations

import json
import os

from . import pack as P
from . import status

PROMPTS = (
    "The capital of France is Paris. The capital of Japan is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Q: Why is the sky blue?\nA:",
)
TOPK = 5


def fingerprint(model, tok_dir) -> dict:
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir)
    out = []
    with torch.no_grad():
        for p in PROMPTS:
            ids = torch.tensor([tok(p)["input_ids"]])
            out.append(model(ids).logits[0].topk(TOPK, -1).indices.tolist())
    return {"version": 1, "topk": TOPK, "prompts": len(PROMPTS), "ids": out}


def compare(a: dict, b: dict, min_top1=0.9, min_overlap=0.7) -> dict:
    """Tolerant comparison: share of positions with equal top-1, mean top-k overlap."""
    if (a["version"], a["topk"], a["prompts"]) != (b["version"], b["topk"], b["prompts"]):
        raise ValueError("incompatible fingerprints")
    top1, overlap, n = 0, 0.0, 0
    for pa, pb in zip(a["ids"], b["ids"]):
        if len(pa) != len(pb):
            raise ValueError("fingerprint prompt length mismatch (different tokenizer?)")
        for x, y in zip(pa, pb):
            top1 += x[0] == y[0]
            overlap += len(set(x) & set(y)) / len(x)
            n += 1
    r = {"top1": top1 / n, "overlap": overlap / n}
    r["ok"] = r["top1"] >= min_top1 and r["overlap"] >= min_overlap
    return r


def evaluate_delta(base_pack, delta_pack, ref_model_dir, tok_dir, text_parquet,
                   seqs=4, length=256, progress=None) -> dict:
    """Apply lazily (base_pack: path or view), then KL(fine-tune || delivered) on
    chat text, plus the delivered model's fingerprint."""
    from . import tlm
    status.step(progress, "Running the fine-tune on the text")
    applied = P.Applied(base_pack, delta_pack)
    toks = tlm.chat_tokens(tok_dir, text_parquet, rows=(2000, 4000), seqs=seqs,
                           length=length, seed=7)
    model = tlm.load(ref_model_dir, ref_model_dir)
    ref = tlm.logprobs(model, toks)
    status.step(progress, "Running base + delta on the text")
    tlm.set_weights(model, tlm.weights_from_pack(applied))
    s = tlm.score(model, toks, ref)
    fp = fingerprint(model, tok_dir)
    return {"kl": s["kl"], "top1_agree": s["top1_agree"], "tokens": int(toks.numel())}, fp


def gate_and_stamp(base_pack, delta_pack, ref_model_dir, tok_dir, text_parquet,
                   max_kl: float | None = None, progress=None) -> dict:
    """Measure, refuse (delete the delta) if KL exceeds max_kl, else record
    `eval` and `fingerprint` in the delta's metadata."""
    ev, fp = evaluate_delta(base_pack, delta_pack, ref_model_dir, tok_dir, text_parquet,
                            progress=progress)
    if max_kl is not None:
        ev["gate_max_kl"] = max_kl
        if ev["kl"] > max_kl:
            os.remove(delta_pack)
            raise ValueError(f"quality gate failed: KL {ev['kl']:.4f} > {max_kl} "
                             f"(delta not written)")
    from . import st
    st.rewrite_metadata(delta_pack, {"eval": json.dumps(ev), "fingerprint": json.dumps(fp)})
    return ev


def check(pack_path, delta_path, cfg_dir, tok_dir) -> dict:
    """User side: fingerprint the delivered .mbp and compare to the delta's."""
    from . import st, tlm
    want = st.SafeFile(delta_path).metadata.get("fingerprint")
    if not want:
        raise ValueError("delta carries no fingerprint")
    model = tlm.load(cfg_dir, pack_path)
    return compare(json.loads(want), fingerprint(model, tok_dir))

