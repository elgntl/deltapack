"""Runtime demo on real models: one base, several fine-tunes.

  adapter mode  all lowrank fine-tunes resident at once, mixed in one batch
  patch mode    swap between fine-tunes, measure the serving pause, roll back

usage: python scripts/runtime_demo.py BASE.mbp CFG_DIR TOKENIZER name=delta.mdp ... [--patch name=delta.mdp ...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from modeldelta.runtime import Runtime  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("cfg"); ap.add_argument("tok")
    ap.add_argument("adapters", nargs="*", help="name=delta.mdp (unmerged lowrank/sign1)")
    ap.add_argument("--patch", nargs="*", default=[], help="name=delta.mdp for patch mode")
    ap.add_argument("--out")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    res = {}

    t0 = time.perf_counter()
    rt = Runtime(a.base, a.cfg)
    res["load_base_s"] = time.perf_counter() - t0

    names = []
    for spec in a.adapters:
        name, path = spec.split("=", 1)
        t0 = time.perf_counter()
        n = rt.load_adapter(name, path)
        res[f"load_adapter_{name}_ms"] = 1e3 * (time.perf_counter() - t0)
        names.append(name)
        print(f"adapter {name}: {n / 1e6:.2f} MB resident")
    res["memory"] = rt.memory_report()

    if names:
        prompt = tok("The most important thing to remember is", return_tensors="pt")["input_ids"]
        batch = prompt.repeat(len(names) + 1, 1)
        route = names + [None]
        t0 = time.perf_counter()
        mixed = rt.logits(batch, route)
        res["mixed_batch_ms"] = 1e3 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        rt.logits(batch)
        res["plain_batch_ms"] = 1e3 * (time.perf_counter() - t0)
        res["next_token_per_route"] = {str(r): tok.decode(mixed[i, -1].argmax())
                                       for i, r in enumerate(route)}
        print("next token per route:", res["next_token_per_route"])

    swaps = []
    for spec in a.patch:
        name, path = spec.split("=", 1)
        t = rt.activate(path)
        t["name"] = name
        swaps.append(t)
        print(f"patch -> {name}: staged {t['stage_ms']:.0f} ms, serving pause {t['pause_ms']:.1f} ms, "
              f"{t['tensors']} tensors")
    if swaps:
        rb = rt.rollback()
        res["rollback"] = rb
        print(f"rollback: staged {rb['stage_ms']:.0f} ms, pause {rb['pause_ms']:.1f} ms")
    res["swaps"] = swaps
    print(json.dumps(res["memory"], indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count() or 1)
    main()
