"""--method auto-v4: faster, smaller deltas with single-pass fused native apply.

Builds on auto-v3 while keeping auto-v3 and all legacy formats untouched:
- Uses codec='v4' (native C++17 4-way interleaved rANS, magic DP4R) instead of slow LZMA.
- Encodes fine-grid differences directly as logical symbols (sym_v4=True) rather than
  packed nibble pairs, achieving tighter entropy coding and single-pass fused apply
  directly into the output tensor (zero intermediate j allocation).
- Automatically reuses matter.py activation importance when PyTorch is installed;
  otherwise falls back to fast analytical row/column energy weighting.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os

import numpy as np

from . import autov3, methods as M, pack as P, status, st
from .adaptive import ConstraintError, _eval_inputs, _folder, _kl, parse_size


def _torch_available() -> bool:
    if os.environ.get("DELTAPACK_V4_NO_TORCH", "") == "1":
        return False
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def _estimate_importance_fast(plan: autov3.Plan, ft, src=None) -> None:
    """Fast pure-NumPy importance estimate when PyTorch is unavailable.

    Prefer the *delta* energy (finetune − base) when a base source is present —
    that matches what the encoder actually spends bytes on. Fall back to the
    finetune weight energy. Row/col factors are L2 means normalized so the
    typical entry is ~1.0, matching the scale matter.py produces.
    """
    for name, layer in plan.layers.items():
        w = st.rows(ft[name].get(name))
        use_delta = (
            src is not None and name in src
            and tuple(src[name].entries[name][1]) == tuple(ft[name].entries[name][1])
        )
        base_rows = st.rows(src[name].get(name)) if use_delta else None
        rows = np.zeros(layer.shape[0], dtype=np.float32)
        cols = np.zeros(layer.shape[1], dtype=np.float32)
        for i in range(0, layer.shape[0], 256):
            blk = np.asarray(w[i:i + 256], dtype=np.float32)
            if use_delta:
                b = np.asarray(base_rows[i:i + 256], dtype=np.float32)
                blk = blk - b
            sq = np.square(blk)
            rows[i:i + blk.shape[0]] = sq.mean(axis=1)
            cols += sq.sum(axis=0)
        cols /= max(layer.shape[0], 1)
        # Soft floor + mild compression of dynamic range so a few hot rows
        # do not starve the rest of the budget (helps quality at tight sizes).
        rows = np.maximum(rows, 1e-12)
        cols = np.maximum(cols, 1e-12)
        # Geometric mean normalization keeps product ≈ constant.
        r_mean = float(np.exp(np.mean(np.log(rows))))
        c_mean = float(np.exp(np.mean(np.log(cols))))
        rows = (rows / max(r_mean, 1e-12)).astype(np.float32)
        cols = (cols / max(c_mean, 1e-12)).astype(np.float32)
        # Mild sqrt compresses outliers (quality at small budgets).
        rows = np.sqrt(rows, dtype=np.float32)
        cols = np.sqrt(cols, dtype=np.float32)
        layer.matters(rows, cols, words=("embed" in name.lower()))


STRICT = 0.015          # a KL limit below this is under what 4-bit codes alone usually reach


def build(base_pack, ft_path, out, target_id, parent_id, base_weights, opt, log, progress,
          target_size, max_kl, eval_text) -> dict:
    """With a KL limit, the unchanged layers are refined too if the changed ones alone can't
    meet it (at once for a strict limit, which saves the tries that would fail)."""
    args = (base_pack, ft_path, out, target_id, parent_id, base_weights, opt, log, progress,
            target_size, max_kl, eval_text)
    if max_kl is None:
        return _build(*args, every=False)
    if max_kl > STRICT:
        try:
            return _build(*args, every=False)
        except ConstraintError:
            if log:
                log(f"KL {max_kl:g} is out of reach with the changed layers: refining all layers")
    return _build(*args, every=True)


def _build(base_pack, ft_path, out, target_id, parent_id, base_weights, opt, log, progress,
           target_size, max_kl, eval_text, every: bool) -> dict:
    # Default to v4 rANS codec while honoring an explicit non-default codec if caller asked.
    opt_v4 = dataclasses.replace(opt, codec="v4") if opt.codec in ("lzma", "v4") else opt
    limit = parse_size(target_size)
    if eval_text and max_kl is None:
        raise ValueError("--eval-text requires --max-kl")
    if max_kl is not None and not (math.isfinite(max_kl) and max_kl > 0):
        raise ValueError("--max-kl must be a number above 0")

    parent = P.Pack(base_pack) if isinstance(base_pack, str) else base_pack
    ft = st.open_model(ft_path)
    src = st.open_model(base_weights) if base_weights else {}
    P.check_source(parent, src, base_weights, progress)
    judge = _eval_inputs(ft_path, eval_text) if eval_text else None
    first, plan = 1, autov3.Plan()

    autov3._look(plan, parent, ft, src, opt_v4, progress, every)
    total = sum(P.weights(ft[n].entries[n][1]) for n in ft)
    used_torch = False
    if plan.layers:
        if _torch_available():
            status.step(progress, "Starting PyTorch")
            texts, first_own = autov3._measure(
                plan, ft_path, total, progress,
                autov3.JUDGES if max_kl is not None and judge is None else 0,
            )
            used_torch = True
            if judge is None:
                judge, first = [x[None] for x in texts], first_own
        else:
            status.step(progress, "Estimating layer importance (fast v4 mode)")
            _estimate_importance_fast(plan, ft, src)

        status.step(progress, "Dividing the bytes")
        plan.price, plan.most = autov3.PRICE / total, autov3.MOST / total
        if limit is None and max_kl is None:
            size, kl = plan.expected(plan.price)
            kl_auto = sum(plan.layers[n].worth(*a[1:]) for n, a in plan.auto.items())
            size_auto = sum(a[0] for a in plan.auto.values())
            if kl > kl_auto:
                plan.price = plan.find(kl_auto, 1, plan.price)
                size, kl = plan.expected(plan.price)
            if size > size_auto:
                plan.price = plan.find(size_auto, 0, plan.price)
    else:
        for _ in range(4):
            getattr(progress, "skip", lambda: None)()

    made = []

    def divide(want, which):
        if made:
            status.step(progress, "Dividing the bytes")
        plan.price = plan.find(want, which, plan.price)

    def make():
        made.append(plan.price)
        size, kl = plan.expected(plan.price)
        plan.info = {"auto_v4": json.dumps({
            "price": plan.price,
            "layers": len(plan.layers),
            "expected_kl": round(kl, 6),
            "codec": opt_v4.codec,
            "all_layers": every,
            "torch_matter": used_torch,
        })}
        meta = P.pack_delta(
            parent, ft_path, out, target_id, parent_id, M.V4, base_weights,
            opt_v4, log, progress=progress, finer=plan,
        )
        return meta, os.path.getsize(out), size, kl

    def judged() -> float:
        status.step(progress, "Judging the result")
        v = P.Applied(parent, out)
        try:
            return _kl(v, _folder(ft_path), judge, first)[0]
        finally:
            v.d.close()

    try:
        if limit is not None:
            meta = autov3._fit(plan, divide, make, limit)
            found = judged() if max_kl is not None else None
        elif max_kl is not None:
            meta, found = autov3._reach(plan, divide, make, judged, max_kl)
        else:
            return make()[0]
        if found is not None:
            if found > max_kl:
                raise ConstraintError(f"quality gate failed: KL {found:.4g} exceeds {max_kl:g}")
            meta["kl"] = f"{found:.12e}"
            st.rewrite_metadata(out, {"kl": meta["kl"], "max_kl": str(max_kl)})
        return meta
    except BaseException:
        if os.path.exists(out):
            os.remove(out)
        raise
