"""--method auto-v3 (SPEC §12): the fine-tune shows itself where precision counts.

Layers that changed little are stored as `auto` does. For those that changed a lot, the
fine-tune writes some texts of its own, and `matter` measures on them how much each row and
column of each layer matters. Then one price of a bit for the whole model (see `fine`) divides
the bytes: between the layers and between the weights in each."""
from __future__ import annotations

import gc
import json
import math
import os

import numpy as np

from . import fine, matter, methods as M, pack as P, quant as Q, st, status
from .adaptive import ConstraintError, _eval_inputs, _folder, _kl, _vision, parse_size
from .work import at, each

PRICE = 0.08            # KL that one more bit for every weight of the model has to be worth
MOST = 1.0              # and the highest price: above it, little of the fine-tune would be left
SMALL = 1.0             # bits per weight that a low-rank change may take to stay one
WIDE = 2                # layers with more inputs per output than this: their errors aren't
                        # made to cancel out (takes much time and memory, brings little)
JUDGES = 32             # further texts by the model, to judge the finished delta with (max_kl)
ROUNDS = 5              # tries to meet a size or KL


class Plan:
    """The layers that get finer grids, and the price of a bit."""

    def __init__(self):
        self.layers, self.price, self.most = {}, 0.0, math.inf
        self.auto = {}                               # of each: _as_auto()
        self.matter, self.info = matter.Matter(), {}

    def __contains__(self, name):
        return name in self.layers

    def expected(self, price: float) -> tuple[float, float]:
        """(bytes, KL) of these layers."""
        c = each(lambda l: l.choose(price), list(self.layers.values()))
        return sum(x.size for x in c), sum(x.kl for x in c)

    def find(self, want: float, which: int, start: float) -> float:
        """The price at which expected()[which] is `want`: more for a higher price if it is the
        KL (1), less if it is the size (0)."""
        up = 1 if which else -1
        off = lambda p: up * math.log(max(self.expected(p)[which], 1e-30) / max(want, 1e-30))
        low = high = start
        a = b = off(start)
        while a > 0 and low > start * 1e-6:
            high, b, low = low, a, low / 4
            a = off(low)
        while b < 0 and high < self.most:
            low, a, high = high, b, min(4 * high, self.most)
            b = off(high)
        if a > 0 or b < 0:
            return low if a > 0 else high
        while high / low > 1.02 and min(-a, b) > 0.005:
            share = min(max(a / (a - b) if b > a else 0.5, 0.1), 0.9)
            p = low * (high / low) ** share
            c = off(p)
            if c > 0:
                high, b = p, c
            else:
                low, a = p, c
        return low if -a < b else high

    def encode(self, name, w, q, s, group, eight):
        """-> (differences, grid) of a layer."""
        l = fine.Layer(w, q, s, group, eight)
        planned = self.layers[name]
        l.r, l.c = planned.r, planned.c
        c = planned.choose(self.price)
        return l.encode(self.price, c, self.matter.inputs.get(name))[0], c.grid


def _as_auto(q, s, w, src, group, eight, some, opt):
    """What new codes as auto stores them would make of a layer, from some of the rows:
    (bytes, the rows, their errors)."""
    part = lambda a: np.concatenate([a[int(i):int(i) + 1] for i in some])
    q, s, w, rows = q[some], s[some], part(w), len(q)
    if eight:
        x = Q.grid8_encode(q, s, w, codec=opt.codec)
        got = Q.grid8_apply(q, s, x)
    else:
        x = Q.grid_encode(q, s, w, group, codec=opt.codec, src=None if src is None else part(src))
        got = Q.grid_apply(q, s, x, group)
    return sum(map(len, x.values())) * rows / len(some), some, Q.dequant(*got, group) - w


def _look(plan, parent, ft, src, opt, progress, every: bool = False):
    """Find the layers that changed a lot; with every, take all layers with codes in the base,
    so that the base's own 4-bit error can be bought back too."""
    copies = P.copied_tables(ft, parent)

    def one(name, _):
        t, pe = ft[name].get(name), parent.tensors[name]
        eight, w = pe["kind"] == "q8g", st.rows(t)
        group = Q.Q8_GROUP if eight else parent.group
        all_ = every and not _vision(name)
        b32 = None
        if name in src and src[name].entries[name][1] == ft[name].entries[name][1]:
            before = src[name].get(name)
            if not all_ and before.dtype == t.dtype and st.same_bytes(before, t):
                return None
            b32 = st.rows(before)
        q, s = (parent.q8g if eight else parent.q4g)(name)
        if all_:
            pass
        elif b32 is None:                            # did it change? its codes tell
            q2, s2 = Q.quantize8(w) if eight else Q.quantize(w, group)
            if np.array_equal(q, q2) and np.array_equal(s, s2):
                return None
        elif not eight and len(P.layers_of(pe)) < P.MAX_LAYERS:
            at("looking for a small change", 0.7)
            kind, (rank, *_) = M.auto_choice(st.Rows(w.shape, lambda p: w[p] - b32[p]), opt)
            if kind == "lowrank" and 16 * rank * sum(w.shape) <= SMALL * w.size:
                return None
        l = fine.Layer(w, q, s, group, eight)
        auto = _as_auto(q, s, w, b32, group, eight, l.some[::2], opt)
        l.forget()
        l.whole = tuple(t.shape)                     # as the model has it
        return l, auto

    names = [n for n in sorted(ft) if n in parent.tensors and n not in copies
             and (pe := parent.tensors[n])["kind"] != "raw"
             and tuple(pe["shape"]) == tuple(ft[n].entries[n][1])
             and ft[n].entries[n][0] in st.FLOAT_DTYPES
             and (pe["kind"] == "q8g" or parent.group % Q.Q8_GROUP == 0)]
    found = P.for_each(names, one, {}, progress, "Finding the layers that changed a lot",
                       P._sizes(names, ft), cost=16)
    plan.layers = {n: r[0] for n, r in found.items() if r}
    plan.auto = {n: r[1] for n, r in found.items() if r}


def _measure(plan, folder, total, progress, judges: int):
    """Run the fine-tune: what matters in it. Returns (texts to judge by, first token)."""
    count = matter.TEXTS
    names = {n: l.whole for n, l in plan.layers.items()}
    model, tok = matter.load(_folder(folder), 4 * total)         # says so if there is no torch
    import torch
    move = status.step(progress, "The fine-tune writes texts of its own", count + judges)
    texts, start = matter.write_texts(model, tok, count + judges, matter.LENGTH, moved=move)
    # How the inputs go together takes memory: first where it takes the least for each weight.
    room, links = matter.room(), set()
    for n in sorted(names, key=lambda n: plan.layers[n].shape[1] / plan.layers[n].shape[0]):
        rows, cols = plan.layers[n].shape
        need = 4 * cols ** 2
        if not plan.layers[n].eight and cols <= WIDE * rows and need <= room:
            room -= need
            links.add(n)
    move = status.step(progress, "Measuring what matters for its answers", count)
    plan.matter = m = matter.measure(model, texts[:count], start, names, links, moved=move)
    del model
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    if not m.rows:
        raise ValueError("auto-v3 doesn't find the layers of the fine-tune's files in the model that "
                         "Transformers makes of them: use --method auto, which doesn't run it")
    for n, l in plan.layers.items():
        rows, cols = (m.rows[n], m.cols[n]) if n in m.rows else m.even(n, l.shape)
        l.matters(rows, cols, n in m.words)
    return texts[count:], start


def build(base_pack, ft_path, out, target_id, parent_id, base_weights, opt, log, progress,
          target_size, max_kl, eval_text) -> dict:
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
    first, plan = 1, Plan()
    _look(plan, parent, ft, src, opt, progress)
    total = sum(P.weights(ft[n].entries[n][1]) for n in ft)
    if plan.layers:
        status.step(progress, "Starting PyTorch")
        texts, first_own = _measure(plan, ft_path, total, progress,
                                    JUDGES if max_kl is not None and judge is None else 0)
        if judge is None:
            judge, first = [x[None] for x in texts], first_own
        status.step(progress, "Dividing the bytes")
        plan.price, plan.most = PRICE / total, MOST / total
        if limit is None and max_kl is None:         # neither worse nor larger than auto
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
        if made:                                     # not the first try
            status.step(progress, "Dividing the bytes")
        plan.price = plan.find(want, which, plan.price)

    def make():
        made.append(plan.price)
        size, kl = plan.expected(plan.price)
        plan.info = {"auto_v3": json.dumps({"price": plan.price, "layers": len(plan.layers),
                                            "expected_kl": round(kl, 6), "texts": matter.TEXTS})}
        meta = P.pack_delta(parent, ft_path, out, target_id, parent_id, M.MEASURED, base_weights,
                            opt, log, progress=progress, finer=plan)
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
            meta = _fit(plan, divide, make, limit)
            found = judged() if max_kl is not None else None
        elif max_kl is not None:
            meta, found = _reach(plan, divide, make, judged, max_kl)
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


def _fit(plan, divide, make, limit):
    """The best delta of at most `limit` bytes."""
    rest, best, before = 0.0, None, None             # rest: what the plan doesn't know of
    for _ in range(ROUNDS):
        if plan.layers:
            divide(max(0.985 * limit - rest, 1.0), 0)
        meta, size, expected, _ = make()
        if size <= limit and (size >= 0.96 * limit or plan.price == before or not plan.layers):
            return meta
        if size <= limit:
            best = plan.price
        elif plan.price == before or not plan.layers:
            break
        rest, before = size - expected, plan.price
    if best is None:
        raise ConstraintError(f"target size {limit:,} bytes is too small for this fine-tune: "
                              f"the smallest delta takes {size:,} bytes")
    plan.price = best
    return make()[0]


def _reach(plan, divide, make, judged, most):
    """The smallest delta with a KL of at most `most`."""
    ratio, best = 1.0, None                          # measured KL / expected KL
    for _ in range(ROUNDS):
        if plan.layers:
            divide(0.93 * most / ratio, 1)
        meta, size, _, kl = make()
        found = judged()
        if found <= most:
            best = plan.price
            if found >= 0.8 * most:
                return meta, found
        if not plan.layers or (found > most and kl < 1e-3 * most):
            break
        ratio = found / max(kl, 1e-30)
    if found > most:
        if best is None:
            raise ConstraintError(f"quality gate failed: the best delta scores KL {found:.4g}, "
                                  f"above {most:g}")
        plan.price = best
        meta = make()[0]
        found = judged()
    return meta, found
