"""Quality + size eval of every delta method, plain and calibrated (v2).

For one (base B, fine-tune F) pair, measured against the original bf16 F on
  wiki  held-out WikiText-2 (8 × 512 tokens)
  chat  F's own greedy answers to 12 held-out UltraChat prompts (answer tokens only)
with KL(F || variant) per token (lower is better), top-1 agreement, perplexity.

Reference rows
  F-4bit RTN / GPTQ   the fine-tune quantized on its own — what people ship
  B-4bit (no delta)   the calibrated base alone
  ideal               calibrated base + exact fp32 update (best any delta can do)
Delta rows all sit on the same calibrated (GPTQ) base pack.

usage: python scripts/eval_pairs.py BASE FT TOKENIZER OUT.json --hb H_base.npz --hf H_ft.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from modeldelta import methods as M  # noqa: E402
from modeldelta import pack as P  # noqa: E402
from modeldelta import st  # noqa: E402
from modeldelta import tlm  # noqa: E402

DELTAS = {  # name -> (method, options, calibrated)
    "grid4": ("grid4", M.Options(), False),
    "grid4 +cal": ("grid4", M.Options(), True),
    "lowrank": ("lowrank", M.Options(), False),
    "lowrank +cal": ("lowrank", M.Options(), True),
    "lowrank +cal +absorb": ("lowrank", M.Options(absorb=True), True),
    "sign1 1.3b": ("sign1", M.Options(outliers=0.01), False),
    "sign1 1.0b +cal": ("sign1", M.Options(outliers=0.0), True),
    "sign1 1.3b +cal": ("sign1", M.Options(outliers=0.01), True),
    "auto +cal +absorb": ("auto", M.Options(absorb=True), True),
}


def wiki_tokens(tok_dir, parquet, seqs=8, length=512):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    text = "".join(pq.read_table(parquet).column("text").to_pylist())
    ids = AutoTokenizer.from_pretrained(tok_dir)(text)["input_ids"][: seqs * length]
    return list(torch.tensor(ids).view(seqs, length))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("ft"); ap.add_argument("tok"); ap.add_argument("out")
    ap.add_argument("--hb", required=True, help="calibration stats of the base")
    ap.add_argument("--hf", required=True, help="calibration stats of the fine-tune")
    ap.add_argument("--wiki", default="models/eval/wikitext2-test.parquet")
    ap.add_argument("--chat", default="models/eval/ultrachat_test_gen.parquet")
    ap.add_argument("--work", default="models/work")
    ap.add_argument("--only", default="")
    a = ap.parse_args()

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    tag = os.path.basename(a.base.rstrip("/")) + "__" + os.path.basename(a.ft.rstrip("/"))
    work = os.path.join(a.work, tag)
    os.makedirs(work, exist_ok=True)
    hb, hf = tlm.load_hessians(a.hb), tlm.load_hessians(a.hf)

    model = tlm.load(a.ft, a.ft)
    wiki = wiki_tokens(a.tok, a.wiki)
    prompts = tlm.chat_prompts(a.tok, a.chat, n=12)
    chat = tlm.generate_reference(model, prompts, new_tokens=160)
    starts = [len(p) for p in prompts]
    ref_w, ref_c = tlm.logprobs(model, wiki), tlm.logprobs(model, chat)
    log(f"reference ready: {sum(map(len, wiki))} wiki + {sum(len(c) - s for c, s in zip(chat, starts))} chat tokens")
    res = {"pair": [a.base, a.ft], "variants": {}}
    if os.path.exists(a.out):  # resume: keep finished rows
        res = json.load(open(a.out))

    def done(name):
        return name in res["variants"]

    def evaluate(name, weights, size=None, extra=None):
        tlm.set_weights(model, weights)
        r = {"wiki": tlm.score(model, wiki, ref_w), "chat": tlm.score(model, chat, ref_c, starts)}
        if size is not None:
            r["download_bytes"] = size
        r.update(extra or {})
        res["variants"][name] = r
        log(f"{name:24s} wiki KL={r['wiki']['kl']:.4f}  chat KL={r['chat']['kl']:.4f}"
            + (f"  {size / 1e6:.2f} MB" if size else ""))
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)

    if not done("ref (bf16 fine-tune)"):
        evaluate("ref (bf16 fine-tune)", tlm.weights_from_safetensors(a.ft))
    for name, path, h in (("F-4bit RTN", "ft_rtn.mbp", None), ("F-4bit GPTQ", "ft_gptq.mbp", hf)):
        if done(name):
            continue
        p = os.path.join(work, path)
        P.pack_base(a.ft, p, hess=h)
        evaluate(name, tlm.weights_from_pack(p), os.path.getsize(p))
    bp = os.path.join(work, "base_gptq.mbp")
    if not os.path.exists(bp):
        P.pack_base(a.base, bp, hess=hb)
    if not done("B-4bit GPTQ (no delta)"):
        evaluate("B-4bit GPTQ (no delta)", tlm.weights_from_pack(bp), 0)

    pb, B, F = P.Pack(bp), st.open_model(a.base), st.open_model(a.ft)
    ideal = {}
    for n in F:
        f32 = st.to_f32(F[n].get(n))
        tm = pb.tensors.get(n)
        ideal[n] = (pb.tensor_f16(n).astype(np.float32) + (f32 - st.to_f32(B[n].get(n)))
                    if tm and tm["kind"] == "q4g" and tuple(tm["shape"]) == f32.shape else f32)
    if not done("ideal (base + exact delta)"):
        evaluate("ideal (base + exact delta)", ideal)
    del ideal

    only = set(x for x in a.only.split(",") if x)
    for name, (method, opt, cal) in DELTAS.items():
        if (only and name not in only) or done(name):
            continue
        dp, op = os.path.join(work, "delta.mdp"), os.path.join(work, "applied.mbp")
        t0 = time.time()
        meta = P.pack_delta(bp, a.ft, dp, method=method, opt=opt,
                            base_weights=a.base,  # also lets grid4 ship unchanged tensors as "same"
                            hess=hf if cal else None)
        secs = time.time() - t0
        P.apply_delta(bp, dp, op)
        evaluate(name, tlm.weights_from_pack(op), os.path.getsize(dp),
                 {"pack_seconds": round(secs, 1), "kinds": json.loads(meta["kinds"])})


if __name__ == "__main__":
    main()
