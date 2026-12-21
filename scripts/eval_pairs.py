"""Quality + size eval: every delta method vs the plain 4-bit fine-tune.

For one (base, fine-tune) pair it builds:
  ref     the original fine-tune (bf16 -> fp32)              <- ground truth
  F-4bit  the fine-tune quantized on its own (q4g)          <- what people ship today
  B-4bit  the 4-bit base with no delta                      <- "did the fine-tune survive?"
  <method> base.mbp + delta.mdp, for each requested method

and reports, on held-out WikiText-2 text: KL(ref || variant) per token, top-1
agreement with ref, perplexity, and download size.

usage: python scripts/eval_pairs.py BASE_DIR FT_DIR TOKENIZER_DIR OUT.json [--seqs 8 --len 512]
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

VARIANTS = {  # name -> (method, options)
    "grid4": ("grid4", M.Options()),
    "lowrank": ("lowrank", M.Options(energy=0.99, max_rank=64)),
    "sign1 (1.0 bit)": ("sign1", M.Options(outliers=0.0)),
    "sign1 (1.3 bit)": ("sign1", M.Options(outliers=0.01)),
    "auto": ("auto", M.Options()),
}


def load_tokens(tok_dir, parquet, seqs, length):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    text = "".join(pq.read_table(parquet).column("text").to_pylist())
    ids = AutoTokenizer.from_pretrained(tok_dir)(text)["input_ids"]
    need = seqs * length
    if len(ids) < need:
        raise SystemExit("not enough text")
    return torch.tensor(ids[:need]).view(seqs, length)


def build_model(cfg_dir):
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(cfg_dir)
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    return m


def set_weights(model, tensors: dict):
    sd = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in tensors.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]  # tied
    if missing or unexpected:
        raise RuntimeError(f"weights mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")


def weights_from_safetensors(path):
    mdl = st.open_model(path)
    return {n: st.to_f32(mdl[n].get(n)) for n in mdl}


def weights_from_pack(path):
    p = P.Pack(path)
    out = {}
    for n, m in p.tensors.items():
        out[n] = (p.tensor_f16(n) if m["kind"].startswith("q4g")
                  else st.to_f32(st.TensorRef(n, m["dtype"], tuple(m["shape"]),
                                              np.frombuffer(p.raw(n), st._NP[m["dtype"]]).reshape(m["shape"]))))
    return out


@torch.no_grad()
def logprobs(model, tokens):
    out = []
    for row in tokens:
        out.append(torch.log_softmax(model(row[None]).logits[0].float(), -1).to(torch.float16))
    return out


@torch.no_grad()
def score(model, tokens, ref):
    kl, agree, nll, n = 0.0, 0, 0.0, 0
    for row, r in zip(tokens, ref):
        lp = torch.log_softmax(model(row[None]).logits[0].float(), -1)
        r32 = r.float()
        kl += float((r32.exp() * (r32 - lp)).sum(-1).sum())
        agree += int((lp.argmax(-1) == r32.argmax(-1)).sum())
        nll -= float(lp[:-1].gather(-1, row[1:, None]).sum())
        n += row.numel()
    seq = tokens.shape[0]
    return {"kl": kl / n, "top1_agree": agree / n,
            "ppl": float(np.exp(nll / (n - seq)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("ft"); ap.add_argument("tok"); ap.add_argument("out")
    ap.add_argument("--parquet", default="models/eval/wikitext2-test.parquet")
    ap.add_argument("--seqs", type=int, default=8)
    ap.add_argument("--len", type=int, default=512)
    ap.add_argument("--work", default="models/work")
    ap.add_argument("--only", default="", help="comma-separated subset of variants")
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tag = os.path.basename(a.base.rstrip("/")) + "__" + os.path.basename(a.ft.rstrip("/"))
    work = os.path.join(a.work, tag)
    os.makedirs(work, exist_ok=True)
    tokens = load_tokens(a.tok, a.parquet, a.seqs, a.len)
    model = build_model(a.ft)
    res = {"pair": [a.base, a.ft], "tokens": int(tokens.numel()), "variants": {}}

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    set_weights(model, weights_from_safetensors(a.ft))
    ref = logprobs(model, tokens)
    res["variants"]["ref (bf16 fine-tune)"] = score(model, tokens, ref)
    log(f"ref {res['variants']['ref (bf16 fine-tune)']}")

    bp, fp = os.path.join(work, "base.mbp"), os.path.join(work, "ft_plain4.mbp")
    P.pack_base(a.base, bp)
    P.pack_base(a.ft, fp)
    for name, path, size in (("F-4bit (plain, own grid)", fp, os.path.getsize(fp)),
                             ("B-4bit (no delta)", bp, 0)):
        set_weights(model, weights_from_pack(path))
        res["variants"][name] = {**score(model, tokens, ref), "download_bytes": size}
        log(f"{name} {res['variants'][name]}")

    # Ideal unmerged delta: 4-bit base + the exact fp32 update. The best any
    # delta on this base can do; the gap to it is what each method loses.
    pb, B, F = P.Pack(bp), st.open_model(a.base), st.open_model(a.ft)
    ideal = {}
    for n in F:
        f32 = st.to_f32(F[n].get(n))
        if n in pb.tensors and pb.tensors[n]["kind"] == "q4g" and tuple(pb.tensors[n]["shape"]) == f32.shape:
            ideal[n] = pb.tensor_f16(n).astype(np.float32) + (f32 - st.to_f32(B[n].get(n)))
        else:
            ideal[n] = f32
    set_weights(model, ideal)
    del ideal
    res["variants"]["ideal (4-bit base + exact delta)"] = score(model, tokens, ref)
    log(f"ideal {res['variants']['ideal (4-bit base + exact delta)']}")

    only = set(x for x in a.only.split(",") if x)
    for name, (method, opt) in VARIANTS.items():
        if only and name not in only:
            continue
        dp, op = os.path.join(work, f"{method}_{opt.outliers}.mdp"), os.path.join(work, "applied.mbp")
        t0 = time.time()
        meta = P.pack_delta(bp, a.ft, dp, method=method,
                            base_weights=None if method == "grid4" else a.base, opt=opt)
        t_pack = time.time() - t0
        P.apply_delta(bp, dp, op)
        set_weights(model, weights_from_pack(op))
        r = score(model, tokens, ref)
        r.update({"download_bytes": os.path.getsize(dp), "pack_seconds": round(t_pack, 1),
                  "kinds": json.loads(meta["kinds"])})
        res["variants"][name] = r
        log(f"{name} {r}")
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
