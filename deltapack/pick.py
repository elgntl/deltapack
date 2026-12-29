"""Base picker: choose the model in a collection whose deltas to all the others
are smallest in total (the collection's "center"), not just the original base.

Costs are estimated with the `auto` method's rules on a deterministic sample of
rows, so the picker is much cheaper than packing every pair.
"""
from __future__ import annotations

import numpy as np

from . import methods as M
from . import pack as P
from . import quant as Q
from . import st
from .work import at


def _sample_rows(a: np.ndarray, frac: float) -> np.ndarray:
    if a.ndim != 2 or frac >= 1:
        return a
    stride = max(1, int(round(1 / frac)))
    return a[::stride]


def pair_cost(d_s: np.ndarray, full_shape, opt: M.Options, *,
              sampled_pair=None) -> tuple[float, float, str]:
    """Estimated bytes and kept-update cosine for one tensor update (sampled rows)."""
    if not np.any(d_s):
        return 0.0, 1.0, "same"
    m, n = full_shape
    sign_bytes = M.sign1_bytes(full_shape, opt)
    r, parts = M.lowrank_plan(d_s, opt)
    # With both checkpoints, follow the actual packer's capped-rank fallback.
    # A caller passing just the difference has no base grid to measure.
    if r is None and sampled_pair is not None and n % 32 == 0:
        src, target = sampled_pair
        q, s = Q.quantize(src, 32)
        streams = Q.grid_encode(q, s, target, 32, codec=opt.codec, src=src)
        updated, scales = Q.grid_apply(q, s, streams, 32)
        if np.array_equal(q, updated) and np.array_equal(s, scales):
            return 0.0, 0.0, "same"
        kept = (Q.dequant(updated, scales, 32).astype(np.float32)
                - Q.dequant(q, s, 32).astype(np.float32))
        cost = sum(map(len, streams.values())) * m / d_s.shape[0]
        return cost, M.fidelity(d_s, kept)["cosine"], "grid4"
    if M.auto_prefers_lowrank(full_shape, r, opt):
        cum = parts[3]
        r_eff = r if r is not None else len(cum)  # target not reached: max rank
        return 2 * max(r_eff, 1) * (m + n), float(np.sqrt(min(cum[r_eff - 1], 1.0))), "lowrank"
    kind, streams, meta = M.encode("sign1", d_s, opt)
    cos = M.fidelity(d_s, M.decode(kind, streams, d_s.shape, meta))["cosine"]
    return sign_bytes, cos, "sign1"


def pick_base(paths: list[str], opt: M.Options | None = None, sample: float = 0.25,
              log=print, progress=None) -> dict:
    if len(paths) < 2:
        raise ValueError("need at least two models")
    opt = opt or M.Options()
    models = [st.open_model(p) for p in paths]
    names = sorted(set.intersection(*(set(m) for m in models)))
    N = len(paths)
    cost = np.zeros((N, N))
    cos_w = np.zeros((N, N))
    energy = np.zeros((N, N))

    def one(name, _):
        """[(base, fine-tune, bytes, update kept, its energy)]"""
        refs = [m[name].get(name) for m in models]
        shapes = {r.shape for r in refs}
        floaty = all(r.dtype in st.FLOAT_DTYPES for r in refs)
        if len(shapes) > 1 or not floaty or refs[0].array.ndim < 2:
            raw = [m[name].get_bytes(name) for m in models]
            return [(c, j, len(raw[j]), 0.0, 0.0) for c in range(N) for j in range(N)
                    if c != j and raw[c] != raw[j]]
        full = Q.mat(refs[0].shape)
        xs = [_sample_rows(st.to_f32(r).reshape(full), sample) for r in refs]
        found = []
        for c in range(N):
            for j in range(N):
                if c != j:
                    at("comparing", 1)
                    d = xs[j] - xs[c]
                    b, cs, _ = pair_cost(d, full, opt, sampled_pair=(xs[c], xs[j]))
                    e = float(np.sum(d.astype(np.float64) ** 2))
                    found.append((c, j, b, cs * e, e))
        return found

    done = P.for_each(names, one, {}, progress, "Comparing the models",
                      P._sizes(names, models[0]), cost=int(16 * N * max(sample, 0.1)))
    for t_i, name in enumerate(names):
        for c, j, b, cs, e in done[name]:
            cost[c, j] += b
            cos_w[c, j] += cs
            energy[c, j] += e
        if log and t_i % 25 == 0:
            log(f"  {t_i + 1}/{len(names)} tensors")
    kept = np.where(energy > 0, cos_w / np.maximum(energy, 1e-30), 1.0)
    totals = cost.sum(axis=1)
    best = int(np.argmin(totals))
    rows = []
    for c in range(N):
        others = [j for j in range(N) if j != c]
        rows.append({"base": paths[c], "total_delta_bytes": float(totals[c]),
                     "mean_update_kept": float(np.mean(kept[c, others])),
                     "deltas": {paths[j]: float(cost[c, j]) for j in others}})
    return {"recommended_base": paths[best], "candidates": rows,
            "sample_rows": sample, "options": vars(opt)}
