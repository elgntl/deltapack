"""One real fine-tune, whole: the size of its delta and how close the result stays.

    python scripts/eval_real.py BASE_REPO FINETUNE_REPO --work DIR --prompts ultrachat_test_gen.parquet

Sizes: the default `deltapack make` file against a plain 4-bit copy of the fine-tune (its
own base pack). Quality: the original fine-tune answers 16 chat questions; then every
model reads those answers, and we compare its next-word probabilities with the original's
(KL, 0 is identical). Prints one JSON line.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download

import deltapack as dp
from deltapack import pack as P
from deltapack import st, tlm


def fetch(repo, work):
    folder = os.path.join(work, repo.replace("/", "__"))
    return snapshot_download(repo, local_dir=folder, ignore_patterns=["*/*"], allow_patterns=[
        "*.json", "*.txt", "*.model", "*.jinja", "model.safetensors"])


def questions(folder, parquet, n):
    """The project's chat questions; without a chat template, the question as it is."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder)
    if tok.chat_template:
        return tlm.chat_prompts(folder, parquet, n=n), True
    import pyarrow.parquet as pq
    rows = pq.read_table(parquet).column("prompt").to_pylist()[slice(*tlm.EVAL_ROWS)]
    ids = (tok(rows[i])["input_ids"] for i in np.random.default_rng(1).permutation(len(rows)))
    return [x for x, _ in zip((x for x in ids if 1 < len(x) <= 256), range(n))], False


def changed(base, ft):
    a, b = st.open_model(base), st.open_model(ft)
    same = [n for n in b if n in a and a[n].get(n).shape == b[n].get(n).shape
            and np.array_equal(st.to_f32(a[n].get(n)), st.to_f32(b[n].get(n)))]
    return len(list(b)) - len(same), len(list(b))


def fill(model, names, get):
    """Put weights into the model one tensor at a time. False if a shape differs."""
    params = model.state_dict(keep_vars=True)
    if any(n in params and params[n].shape != get(n).shape for n in names):
        return False
    todo = set(params) - set(names)
    if "lm_head.weight" in todo:                        # stored without its own output layer
        names = [*names, "lm_head.weight"]
        todo.remove("lm_head.weight")
    assert not todo, f"missing weights: {sorted(todo)[:4]}"
    with torch.no_grad():
        for n in names:
            source = n if n in get.names else "model.embed_tokens.weight"
            if n in params:
                params[n].copy_(torch.from_numpy(np.ascontiguousarray(get(source), "f4")))
    return True


def reader(names, get):
    get.names = set(names)
    return list(names), get


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("finetune")
    ap.add_argument("--work", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--questions", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=64)
    a = ap.parse_args()
    base, ft = fetch(a.base, a.work), fetch(a.finetune, a.work)
    r = {"base": a.base, "finetune": a.finetune, "deltapack": dp.__version__}
    r["changed"], r["tensors"] = changed(base, ft)
    if not r["changed"]:
        print(json.dumps({**r, "skip": "no weight differs from the base"}))
        return
    bp = base + ".mbp"
    if not os.path.exists(bp):
        dp.base(base, bp, quiet=True)
    t = time.time()
    delta = dp.make(bp, ft, ft + ".mdp", base_weights=base, quiet=True)
    r["seconds"] = round(time.time() - t)
    copy = dp.base(ft, ft + ".copy.mbp", quiet=True)
    view = P.Applied(bp, delta)
    view.verify()
    files = sum(len(view.d.get_bytes("__files__/" + n)) for n, m in view.dfiles.items()
                if m["kind"] in ("new", "patch"))
    r.update(delta=os.path.getsize(delta), copy=os.path.getsize(copy), delta_files=files,
             kinds=dp.info(delta)["kinds"])

    asked, r["chat"] = questions(ft, a.prompts, a.questions)
    model, src = tlm.build_model(ft), st.open_model(ft)
    assert fill(model, *reader(src, lambda n: st.to_f32(src[n].get(n))))
    answers = tlm.generate_reference(model, asked, a.tokens)
    start = [len(q) for q in asked]
    ref = tlm.logprobs(model, answers)
    r["tokens"] = int(sum(len(s) - len(q) for s, q in zip(answers, asked)))
    for name, pack in (("delta", view), ("copy", P.Pack(copy)), ("base", P.Pack(bp))):
        if not fill(model, *reader(pack.tensors, lambda n, p=pack: p.tensor_f32(n))):
            r[f"{name}_kl"] = None                      # the base has other shapes
            continue
        s = tlm.score(model, answers, ref, start)
        r[f"{name}_kl"], r[f"{name}_top1"] = round(s["kl"], 5), round(s["top1_agree"], 4)
    print(json.dumps(r))


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
