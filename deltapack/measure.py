"""Phase 0: measure how compressible a (base, fine-tune) pair is.

Streams one tensor at a time, so a 7B pair needs ~one tensor of RAM, not a model.
"""
from __future__ import annotations

import numpy as np

from . import methods as M
from . import pack as P
from . import quant as Q
from . import st


def tensor_stats(b32: np.ndarray, f32: np.ndarray, group: int, svd_rank: int = 0,
                 methods=(), opt: M.Options | None = None) -> dict:
    d = f32 - b32
    rms_b = float(np.sqrt(np.mean(b32.astype(np.float64) ** 2))) or 1.0
    rms_d = float(np.sqrt(np.mean(d.astype(np.float64) ** 2)))
    r = {"n": int(b32.size), "rel_rms": rms_d / rms_b,
         "moved_1pct": float(np.mean(np.abs(d) > 0.01 * rms_b)),
         "changed_exact": float(np.mean(d != 0))}
    if Q.eligible(b32.shape, "F32", group):
        qB, sB = Q.quantize(b32, group)
        streams = Q.grid_encode(qB, sB, f32, group, src=b32)
        qF, sF = Q.grid_apply(qB, sB, streams, group)
        n_groups = sB.size
        n_esc = len(Q.unz(streams["esc_idx"], 4 * n_groups)) // 4
        # Small-update erasure: how much of the true update F−B survives as the
        # update the shipped model actually applies, deq(F on grid) − deq(B).
        kept = (Q.dequant(qF, sF, group).astype(np.float64)
                - Q.dequant(qB, sB, group).astype(np.float64)).ravel()
        dd = d.astype(np.float64).ravel()
        denom = float(np.linalg.norm(kept) * np.linalg.norm(dd))
        r.update({
            "codes_changed": float(np.mean(qF != qB)),
            "escape_groups": n_esc / n_groups,
            # A nonzero change rounded entirely away counts as zero retention.
            # An unchanged source has no update to score.
            "update_cosine": float(kept @ dd) / denom if denom else (0.0 if np.any(dd) else None),
            "q4_bytes": b32.size // 2 + 2 * n_groups,
            "delta_bytes": sum(len(v) for v in streams.values()),
        })
        energy = float(np.sum(d.astype(np.float64) ** 2))
        r["energy"] = energy
        r["methods"] = {"grid4": {"bytes": r["delta_bytes"], "cosine": r["update_cosine"],
                                  "kind": "grid4"}}
        for meth in methods:
            if meth == "grid4":
                continue
            if energy == 0:
                r["methods"][meth] = {"bytes": 0, "cosine": 1.0, "kind": "same"}
                continue
            if meth == "auto":  # same choice as the packer (grid4 where the rank cap binds)
                choice, plan = M.auto_choice(d, opt or M.Options())
                if choice == "grid4":
                    r["methods"][meth] = dict(r["methods"]["grid4"])
                    continue
                kind, streams, dmeta = M.encode_auto(d, opt or M.Options(), plan)
            else:
                kind, streams, dmeta = M.encode(meth, d, opt or M.Options())
            fid = M.fidelity(d, M.decode(kind, streams, d.shape, dmeta))
            r["methods"][meth] = {"bytes": sum(len(v) for v in streams.values()),
                                  "cosine": fid["cosine"], "rel_err": fid["rel_err"],
                                  "kind": kind, **dmeta}
    if svd_rank and min(d.shape[-2:] if d.ndim == 2 else (0,)) > svd_rank:
        sv = np.linalg.svd(d.astype(np.float32), compute_uv=False)
        e = sv.astype(np.float64) ** 2
        r[f"energy_rank{svd_rank}"] = float(e[:svd_rank].sum() / max(e.sum(), 1e-30))
    return r


def measure(base_path: str, ft_path: str, group: int = 64, svd_rank: int = 0,
            svd_max_elems: int = 4_000_000, log=print, methods=(),
            opt: M.Options | None = None, progress=None) -> dict:
    """methods: extra delta methods to compare (lowrank, sign1, auto); grid4 always runs."""
    B, F = st.open_model(base_path), st.open_model(ft_path)
    rows, tot = [], {"n": 0, "q4_bytes": 0, "delta_bytes": 0, "moved": 0.0,
                     "codes_changed": 0.0, "raw_bytes": 0, "q4_n": 0,
                     "cos": 0.0, "cos_n": 0}
    only_b, only_f = sorted(set(B) - set(F)), sorted(set(F) - set(B))
    both = sorted(set(B) & set(F))

    def one(name, _):
        """The numbers of one tensor, None if the two can't be compared."""
        tb, tf = B[name].get(name), F[name].get(name)
        if tb.shape != tf.shape or tb.dtype not in st.FLOAT_DTYPES or tf.dtype not in st.FLOAT_DTYPES:
            return None
        b32, f32 = st.to_f32(tb), st.to_f32(tf)
        if b32.ndim > 2:  # conv kernels: matrix view (SPEC §3.1)
            b32, f32 = b32.reshape(Q.mat(b32.shape)), f32.reshape(Q.mat(f32.shape))
        rank = svd_rank if b32.size <= svd_max_elems else 0
        return tensor_stats(b32, f32, group, rank, methods, opt)

    stats = P.for_each(both, one, {}, progress, "Comparing the models", P._sizes(both, B), cost=48)
    for name in both:
        r = stats[name]
        if r is None:
            tot["raw_bytes"] += F[name].entries[name][3] - F[name].entries[name][2]
            rows.append({"name": name, "note": "raw (shape/dtype mismatch)"})
            continue
        r["name"] = name
        rows.append(r)
        tot["n"] += r["n"]
        tot["moved"] += r["moved_1pct"] * r["n"]
        if "q4_bytes" in r:
            tot["q4_bytes"] += r["q4_bytes"]
            tot["delta_bytes"] += r["delta_bytes"]
            tot["codes_changed"] += r["codes_changed"] * r["n"]
            tot["q4_n"] += r["n"]
            if r["update_cosine"] is not None and np.isfinite(r["update_cosine"]):
                tot["cos"] += r["update_cosine"] * r["n"]
                tot["cos_n"] += r["n"]
        elif r["changed_exact"] > 0:
            tot["raw_bytes"] += F[name].entries[name][3] - F[name].entries[name][2]
        cosine = r.get("update_cosine")
        cosine_text = f"{cosine:.3f}" if cosine is not None else "n/a"
        log(f"{name:60s} rel_rms={r['rel_rms']:.4f} moved={r['moved_1pct']:.3f}"
            + (f" codes_chg={r['codes_changed']:.4f} esc={r['escape_groups']:.4f}"
               f" upd_cos={cosine_text}"
               f" ratio={r['q4_bytes'] / max(r['delta_bytes'], 1):.1f}x" if "q4_bytes" in r else ""))
    for name in only_f:
        tot["raw_bytes"] += F[name].entries[name][3] - F[name].entries[name][2]
    # per-method totals; cosine weighted by update energy (what matters is
    # how much of the change survives, not how many tensors barely moved)
    meth = {}
    for r in rows:
        for k, v in r.get("methods", {}).items():
            a = meth.setdefault(k, {"bytes": 0, "cw": 0.0, "e": 0.0, "kinds": {}})
            a["bytes"] += v["bytes"]
            if r["energy"] > 0 and v["cosine"] is not None and np.isfinite(v["cosine"]):
                a["cw"] += v["cosine"] * r["energy"]
                a["e"] += r["energy"]
            a["kinds"][v["kind"]] = a["kinds"].get(v["kind"], 0) + 1
    by_method = {}
    for k, a in meth.items():
        total = a["bytes"] + tot["raw_bytes"]
        by_method[k] = {"delta_bytes": total,
                        "x_smaller_than_q4": tot["q4_bytes"] / max(total, 1),
                        "bits_per_weight": 8 * total / max(tot["q4_n"], 1),
                        "update_cosine": a["cw"] / a["e"] if a["e"] else 1.0,
                        "kinds": a["kinds"]}
    n = max(tot["n"], 1)
    summary = {
        "tensors_compared": len(rows), "only_in_base": only_b, "only_in_finetune": only_f,
        "moved_1pct": tot["moved"] / n,
        "codes_changed_on_base_grid": tot["codes_changed"] / max(tot["q4_n"], 1),
        "update_cosine_on_base_grid": tot["cos"] / tot["cos_n"] if tot["cos_n"] else None,
        "q4_model_bytes": tot["q4_bytes"],
        "delta_bytes_est": tot["delta_bytes"] + tot["raw_bytes"],
        "raw_bytes": tot["raw_bytes"],
    }
    summary["by_method"] = by_method
    summary["delta_fraction_of_q4"] = summary["delta_bytes_est"] / max(tot["q4_bytes"], 1)
    summary["verdict"] = ("promising (<5% moved)" if summary["moved_1pct"] < 0.05 else
                          "poor (>50% moved)" if summary["moved_1pct"] > 0.5 else "middling")
    return {"summary": summary, "tensors": rows}
