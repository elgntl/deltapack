"""Reproduce the synthetic adaptive encoder comparisons without downloading models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import tempfile
import time

import numpy as np

import deltapack as dp
from deltapack import methods as M, st


def model(path, tensors):
    path.mkdir()
    st.write(str(path / "model.safetensors"), tensors)
    return str(path)


def measure(folder, source, target, cap=None):
    folder.mkdir()
    src = model(folder / "source", source)
    dest = model(folder / "target", target)
    base = dp.base(src, str(folder / "source.mbp"), quiet=True)
    results = {}
    for method in ("auto", "auto-v2"):
        start = time.perf_counter()
        d = dp.make(base, dest, str(folder / f"{method}.mdp"), method=method,
                    base_weights=src, opt=M.Options(max_rank=16, codec="zlib"),
                    target_size=cap if method == "auto-v2" else None, quiet=True)
        pack_ms = 1000 * (time.perf_counter() - start)
        start = time.perf_counter()
        v = dp.open(base, d)
        weights = {n: v.tensor_f32(n) for n in sorted(target)}
        load_ms = 1000 * (time.perf_counter() - start)
        v.verify()
        err = sum(float(np.sum(np.square(weights[n] - w, dtype=np.float64))) for n, w in target.items())
        norm = sum(float(np.sum(np.square(w, dtype=np.float64))) for w in target.values())
        results[method] = dict(bytes=Path(d).stat().st_size, root=v.root,
                               payload=sum(b - a for _, _, a, b in v.d.entries.values()),
                               kinds=dp.info(d)["kinds"], relative_rms=(err / norm) ** .5,
                               pack_ms=round(pack_ms, 3), load_ms=round(load_ms, 3))
    return results


def run(folder):
    rng = np.random.default_rng(212)
    a = rng.normal(0, .05, (256, 256)).astype("f")
    lr = (rng.normal(0, .1, (256, 1)) @ rng.normal(0, .1, (1, 256))).astype("f")
    spikes = np.zeros_like(a)
    spikes.ravel()[::200] = rng.normal(size=spikes.ravel()[::200].size) * .2
    row, block, sparse = a.copy(), a.copy(), a.copy()
    row[12] = rng.normal(size=256)
    block[55, 32:64] = rng.normal(size=32)
    sparse[0, 0] += .001
    targets = {"one_row": row, "one_block": block, "one_value": sparse,
               "rank_one": a + lr, "rank_one_spikes": a + lr + spikes,
               "binary": a + .03 * np.sign(rng.normal(size=a.shape)).astype("f"),
               "dense": a + rng.normal(size=a.shape).astype("f"), "same": a}
    vocab = rng.normal(0, .02, (4096, 512)).astype("f")
    key = "lm_head.weight"
    results = {"append_vocab": measure(folder / "vocab", {key: vocab},
                                       {key: np.vstack((vocab, 2 * vocab[:4]))})}
    for case, weights in targets.items():
        results[case] = measure(folder / case, {"w": a}, {"w": weights})
    for cap in ("128KiB", "512KiB"):
        results[cap] = measure(folder / cap, {k: a for k in targets}, targets, cap)
        assert results[cap]["auto-v2"]["bytes"] <= (128 if cap == "128KiB" else 512) * 1024
    assert results["append_vocab"]["auto"]["root"] == results["append_vocab"]["auto-v2"]["root"]
    models = [model(folder / f"model-{i}", {"w": w}) for i, w in
              enumerate([a, a + lr, a + lr + spikes])]
    collections = {}
    for depth in (1, 3):
        manifest = dp.collection(models, folder / f"tree-{depth}", root=0, max_depth=depth,
                                 opt=M.Options(max_rank=16, codec="zlib"), quiet=True)
        for i in range(3):
            dp.open_collection(folder / f"tree-{depth}", i)
        collections[str(depth)] = manifest
    return dict(version=dp.__version__, python=platform.python_version(), numpy=np.__version__,
                machine=platform.machine(), seed=212, max_rank=16, codec="zlib",
                trials=results, collections=collections)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="write measurements as JSON")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        report = run(Path(tmp))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("case                  auto B       v2 B     auto RMS    v2 RMS      v2 kinds")
    for name, trial in report["trials"].items():
        x, y = trial["auto"], trial["auto-v2"]
        print(f"{name:20} {x['bytes']:9,d}  {y['bytes']:9,d}  {x['relative_rms']:10.6f}"
              f" {y['relative_rms']:10.6f}   {y['kinds']}")
    for depth, tree in report["collections"].items():
        print(f"depth {depth}, {tree['total_bytes']:,} B, parents",
              [n["parent"] for n in tree["models"]])
