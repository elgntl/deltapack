"""Adaptive encoder. Only the current tensor and its alternatives live in RAM."""
from __future__ import annotations

import collections
import importlib
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from . import files as F, gpu, methods as M, pack as P, patches as X, quant as Q, st, status


class ConstraintError(ValueError):
    """No plan found for this parent within the requested limits."""


def parse_size(s):
    if s is None:
        return None
    m = re.fullmatch(r"([0-9]+(?:[.][0-9]+)?)\s*([kmgt]?i?b)?", str(s).strip().lower())
    if not m or m[2] == "ib":
        raise ValueError("size must be bytes or a size like 50MB or 48MiB")
    unit = m[2] or "b"
    factor = (1024 if "i" in unit else 1000) ** "bkmgt".index(unit[0])
    size = int(Decimal(m[1]) * factor)
    if size < 1:
        raise ValueError("size must be positive")
    return size


def energy(a, h=None):
    if h is not None:
        return max(0., M.output_energy(a, h))
    return float(np.sum(np.square(a, dtype=np.float32), dtype=np.float64))


@dataclass
class Candidate:
    entry: dict
    blobs: dict
    loss: float
    error: float
    cost: int = 0
    lost: float = 0.       # share of the edit's energy that doesn't arrive, can exceed 1
    edit: float = 0.       # the edit's energy
    keeps: bool = True     # carries the edit well enough, see _mark_keepers

    def estimate(self, name):
        # Include stream names, offset fields and escaped JSON. Final allocation
        # uses the exact serialized header, including padding and file streams.
        header = {}
        for k, v in self.blobs.items():
            header[name + "::" + k] = {"dtype": "U8", "shape": [len(v)],
                                        "data_offsets": [0, len(v)]}
        self.cost = (sum(map(len, self.blobs.values())) + len(st._header_bytes(header))
                     + len(json.dumps(json.dumps(self.entry, sort_keys=True))))
        return self


def _raw(t):
    data = t.array.tobytes()
    return Candidate(dict(kind="raw", dtype=t.dtype, shape=list(t.shape),
                          sha256_out=Q.digest_raw(t.dtype, t.shape, data)), {"raw": data}, 0., 0.)


def _quantized(shape, bits, q, s, group):
    if bits == 8:
        dg = Q.digest_q8g(shape, q, s)
        streams = {"codes8": q.astype("i1", copy=False).tobytes()}
    else:
        dg = Q.digest_q4g(shape, q, s, group)
        streams = {"codes": Q.pack_nibbles(q)}
    streams["scales"] = s.astype("<f2", copy=False).tobytes()
    return dg, streams


def _indexed(kind, shape, bits, q, s, group, dg, pos=None):
    payload = X.encode(kind, q, s, bits, group, pos)
    entry = dict(kind=kind, bits=bits, shape=shape, sha256_out=dg,
                 count=len(q) if pos is None else len(pos), streams=sorted(payload),
                 payload_sha256=M.stream_hash(payload))
    return entry, payload


def _layers(d, opt, method, h, fit, budgeting):
    """Factorize once. Reuse the SVD for multiple rates and residual choices."""
    if method in ("auto-v2", "sparse") and (method == "sparse" or np.count_nonzero(d) <= d.size / 8):
        yield ("sparse", *X.residual(d))
    if method == "sparse" or not np.any(d):
        return
    if method == "auto-v2":
        yield ("sign1", *M.sign1_encode(d, opt, h))
    r, parts = M.lowrank_plan(d, opt, h)
    if parts is None:
        return
    cap = r or len(parts[1])
    ranks = {cap}
    if budgeting or method == "lowrank+sparse" or opt.outliers > 0:
        ranks.update(i for i in (1, 4, 16, 32) if i < cap)
    elif cap > 1:
        ranks.add(1)
    # A few large spikes can consume the first singular vectors. Also try a
    # trimmed fit when the largest entries carry disproportionate energy.
    target = fit if fit is not None else d
    if 0 < opt.outliers < 0.2 and np.count_nonzero(target) > target.size * opt.outliers:
        cut = max(1, math.ceil(target.size * opt.outliers))
        pos = np.argpartition(np.abs(target.ravel()), target.size - cut)[-cut:]
        if energy(target.ravel()[pos]) > energy(target) * 0.25:
            clean = target.copy()
            clean.reshape(-1)[pos] = 0
            _, smooth = M.lowrank_plan(clean, opt, h)
            if smooth is not None:
                for rank in sorted(ranks):
                    streams, meta = M.lowrank_encode(clean, opt, plan=(rank, smooth))
                    residual = target - M.lowrank_decode(streams, d.shape, meta)
                    extra, count = X.residual(residual, opt.outliers)
                    yield "lowrank+sparse", {**streams, **extra}, {**meta, **count}
    for rank in sorted(ranks):
        streams, meta = M.lowrank_encode(d, opt, plan=(rank, parts), H=h, d_fit=fit)
        if method == "auto-v2":
            yield "lowrank", streams, meta
        if opt.outliers > 0 or method == "lowrank+sparse":
            residual = (fit if fit is not None else d) - M.lowrank_decode(streams, d.shape, meta)
            extra, count = X.residual(residual, opt.outliers)
            yield "lowrank+sparse", {**streams, **extra}, {**meta, **count}


def choices(parent, name, t, src, out8, opt, method, h, budget, exact, equal):
    """Yield candidates scored against both delivered weights and true updates."""
    pe = parent.tensors.get(name)
    if t is None:
        yield Candidate({"kind": "deleted"}, {}, 0., 0.)
        return
    shape = list(t.shape)
    same_shape = pe is not None and pe["shape"] == shape
    if same_shape and pe["kind"] == "raw" and pe["dtype"] == t.dtype and (
            equal or parent.raw(name) == t.array.tobytes()):
        yield Candidate(dict(kind="same", sha256_out=pe["sha256"]), {}, 0., 0.)
        return
    bits = 8 if (pe and pe["kind"] == "q8g") or (not same_shape and name in out8) else 4
    g = Q.Q8_GROUP if bits == 8 else parent.group
    if not Q.eligible(t.shape, t.dtype, g):
        yield _raw(t)
        return
    mat = Q.mat(shape)
    w = st.to_f32(t).reshape(mat)
    if not np.isfinite(w).all():
        raise ValueError(f"{name}: non-finite source weights")
    if equal and same_shape and method != "full":
        loss = energy(parent.tensor_f32(name).reshape(mat) - w, h)
        yield Candidate(dict(kind="same", sha256_out=pe["sha256"]), {}, loss,
                        math.sqrt(loss / max(energy(w, h), 1e-30)))
        if exact:
            yield _raw(t)
        return
    def quantize(a):
        if bits == 8:
            return Q.quantize8(a)
        q, scales = Q.quantize(a, g)
        if h is not None:
            from .calib import gptq_codes
            q = gptq_codes(a, scales, h, g)
        return q, scales

    plain = pe is not None and pe["kind"] == f"q{bits}g"
    getter = parent.q8g if bits == 8 else parent.q4g
    # Calibrated parents can use a different rounding rule for the prefix.
    grows = (plain and len(shape) == 2 and pe["shape"][1:] == shape[1:]
             and shape[0] > pe["shape"][0])
    if grows and method in ("auto-v2", "append_rows"):
        old = pe["shape"][0]
        qb, sb = getter(name)
        if src is not None and tuple(pe["shape"]) == src.shape:
            match = np.array_equal(w[:old], st.to_f32(src))
        else:
            qp, sp = quantize(w[:old])
            match = np.array_equal(qp, qb) and np.array_equal(sp.view("u2"), sb.view("u2"))
        if match:
            qt, stail = quantize(w[old:])
            q, s = np.vstack((qb, qt)), np.vstack((sb, stail))
            dg = Q.digest_q8g(shape, q, s) if bits == 8 else Q.digest_q4g(shape, q, s, g)
            entry, payload = _indexed("append_rows", shape, bits, qt, stail, g, dg)
            loss = energy(Q.dequant(q, s, g).astype(np.float32) - w, h)
            yield Candidate(entry, payload, loss, math.sqrt(loss / max(energy(w, h), 1e-30)))
            if exact:
                yield _raw(t)
            return
    baseline = max(energy(w, h), 1.e-30)
    q, s = quantize(w)
    independent = Q.dequant(q, s, g).astype(np.float32)
    qerr = energy(independent - w, h)
    dg, blobs = _quantized(shape, bits, q, s, g)
    full = Candidate(dict(kind=f"q{bits}g", shape=shape, sha256_out=dg), blobs,
                     qerr, math.sqrt(qerr / baseline))
    if exact:
        yield _raw(t)
    if method == "full" or not same_shape or not (plain or pe["kind"].startswith("q4g+")):
        yield full
        return
    qb, sb = getter(name)
    previous = parent.tensor_f32(name).reshape(mat)
    if method == "auto-v2" and np.array_equal(w, previous):
        yield Candidate(dict(kind="same", sha256_out=pe["sha256"]), {}, 0., 0.)
        return
    original = (st.to_f32(src).reshape(mat) if src is not None and src.shape == t.shape
                and src.dtype in st.FLOAT_DTYPES else None)
    d = w - original if original is not None else None
    del original
    # If only the pack exists, never fit an adapter to the quantization noise.
    if d is None and method in X.RESIDUAL and bits == 4:
        raise ValueError(f"{name}: {method} requires matching --base-weights")
    delta_energy = energy(d, h) if d is not None else 0.

    def score(actual):
        err = energy(actual - w, h)
        # Prefer preserving real small changes over rounding them to zero.
        lost = energy((actual - previous) - d, h) if d is not None else 0.
        return dict(loss=err + min(lost, delta_energy), error=math.sqrt(err / baseline),
                    lost=lost / delta_energy if delta_energy else 0., edit=delta_energy)

    fresh = score(independent)
    full = Candidate(full.entry, full.blobs, **fresh)
    del independent
    # A full copy that collapses back to the parent cannot carry the update.
    # Keep it only as a fallback when no useful encoding fits the rank cap.
    erased = dg == pe["sha256"] and delta_energy > 0 and bits == 4
    if method == "auto-v2" and not erased:
        yield full
    if plain and method in ("auto-v2", "replace_rows", "sparse_blocks"):
        groups = np.any((qb != q).reshape(len(q), -1, g), axis=2) | (sb.view("u2") != s.view("u2"))
        if not groups.any():
            if not delta_energy or method != "auto-v2":
                yield Candidate(dict(kind="same", sha256_out=pe["sha256"]), {}, **fresh)
        else:
            for kind, changed in (("replace_rows", groups.any(axis=1)), ("sparse_blocks", groups)):
                if method not in ("auto-v2", kind):
                    continue
                if method == "auto-v2" and np.all(changed):
                    continue
                pos = np.flatnonzero(changed)
                entry, payload = _indexed(kind, shape, bits, q, s, g, dg, pos)
                yield Candidate(entry, payload, **fresh)
        if method != "auto-v2":
            return
    if method == "append_rows" or (not plain and method in X.INDEXED):
        yield full
        return
    have_grid = False
    if method == "auto-v2" or bits == 8:
        if bits == 8:
            streams = Q.grid8_encode(qb, sb, w, codec=opt.codec)
            qf, sf = Q.grid8_apply(qb, sb, streams)
            out = Q.digest_q8g(shape, qf, sf)
        else:
            if h is None:
                streams = Q.grid_encode(qb, sb, w, g, codec=opt.codec, src=st.to_f32(src)
                                        .reshape(mat) if plain and d is not None else None)
            else:
                from .calib import gptq_codes
                grid = Q.grid_plan(sb, w, g, qB=qb)
                streams = Q.grid_encode(qb, sb, w, g, codec=opt.codec, plan=grid,
                                        qF=gptq_codes(w, grid[1], h, g))
            qf, sf = Q.grid_apply(qb, sb, streams, g)
            out = Q.digest_q4g(shape, qf, sf, g)
        actual = Q.dequant(qf, sf, g).astype(np.float32)
        scores = score(actual)
        if out == pe["sha256"]:
            if not delta_energy or bits == 8:
                yield Candidate(dict(kind="same", sha256_out=out), {}, **scores)
        else:
            entry = dict(kind=f"grid{bits}", shape=shape, sha256_out=out,
                         payload_sha256=M.stream_hash(streams))
            have_grid = True
            yield Candidate(entry, streams, **scores)
        del qf, sf, actual, streams
    if bits != 4 or d is None or not delta_energy:
        if method in X.RESIDUAL and bits == 4 and not delta_energy:
            yield full
        return
    if len(P.layers_of(pe)) >= P.MAX_LAYERS:
        if method in X.RESIDUAL:
            raise ValueError(f"{name}: adapter stack is full")
        if erased and not have_grid:
            yield Candidate(dict(kind="same", sha256_out=dg), {}, **fresh)
        return
    base = previous if plain else Q.dequant(qb, sb, g).astype(np.float32) + parent.delta_f32(name)
    have_adapter = False
    fit = w - base if opt.absorb else None
    for kind, streams, meta in _layers(d, opt, method, h, fit, budget):
        update = M.decode(kind, streams, mat, meta)
        actual = (base + update).astype(np.float16).astype(np.float32)
        if not np.isfinite(actual).all():
            continue
        scores = score(actual)
        lost = energy(update - d, h) / delta_energy
        # Without an explicit budget the energy target is a floor for adapters.
        if method == "auto-v2" and not budget and lost > _floor(opt) and not opt.absorb:
            continue
        if opt.absorb:
            # The update also undoes some of the base's rounding error, so it moves more
            # than the edit. Look only along the edit's own direction.
            arrived = (energy(update, h) / delta_energy + 1 - lost) / 2
            lost = (1 - arrived) ** 2
        scores["lost"] = lost
        entry = dict(kind=kind, shape=shape, streams=sorted(streams), delta_meta=meta,
                     payload_sha256=M.stream_hash(streams),
                     sha256_out=M.digest_unmerged(kind, pe["sha256"], streams, meta))
        have_adapter = True
        yield Candidate(entry, {"d::" + k: v for k, v in streams.items()}, **scores)
    if erased and not (have_adapter or have_grid) and method == "auto-v2":
        yield Candidate(dict(kind="same", sha256_out=dg), {}, **fresh)


def _serialize(fixed, selected, files, spool, dest=None):
    """Size prediction uses the writer's actual header serializer."""
    tensors = {n: c.entry for n, c in selected.items()}
    for n, e in tensors.items():
        if e["kind"] == "copy":
            tensors[n] = dict(e, sha256_out=tensors[e["of"]]["sha256_out"])
    out = {n: e["sha256_out"] for n, e in tensors.items() if e["kind"] != "deleted"}
    counts = collections.Counter(t["kind"] for t in tensors.values())
    meta = dict(fixed, tensors=json.dumps(tensors, sort_keys=True),
                kinds=json.dumps(counts, sort_keys=True), root_sha256_out=P.root_hash(out))
    locations = {n + "::" + k: span for n, c in selected.items() for k, span in c.blobs.items()}
    header, offset = {}, 0
    for key, (start, length) in locations.items():
        header[key] = dict(dtype="U8", shape=[length], data_offsets=[offset, offset + length])
        offset += length
    for key, data in files.items():
        header[key] = dict(dtype="U8", shape=[len(data)], data_offsets=[offset, offset + len(data)])
        offset += len(data)
    header["__metadata__"] = {k: str(v) for k, v in meta.items()}
    size = offset + len(st._header_bytes(header))
    if dest is not None:
        writer = st.Writer(dest)
        try:
            for key, (start, length) in locations.items():
                spool.seek(start)
                payload = spool.read(length)
                if len(payload) != length:
                    raise OSError("incomplete temporary stream")
                writer[key] = P._u8(payload)
            for key, data in files.items():
                writer[key] = P._u8(data)
            writer.close(meta)
        except BaseException:
            writer.abort()
            raise
        if os.path.getsize(dest) != size:
            raise RuntimeError("serialized size differed from planned size")
    return size, meta


def _allocate(bank, size_of, limit, goal):
    # Start at the smallest representation. Each selected representation is a valid pack.
    # Pay for the edits themselves first, then lower the remaining error.
    plan = {n: row[0] for n, row in bank.items()}
    if limit is None:
        if goal == "quality":
            return {n: min(row, key=lambda c: (c.loss, c.cost)) for n, row in bank.items()}
        return plan
    initial = size_of(plan)
    if initial > limit:
        raise ConstraintError(f"target size {limit:,} bytes too small for the smallest plan "
                         f"found ({initial:,} bytes including files and metadata)")
    _upgrade(plan, bank, size_of, limit, lambda c: min(1., c.lost) * c.edit,
             lambda cur, alt: alt.keeps and not cur.keeps)
    if goal == "quality":
        _upgrade(plan, bank, size_of, limit, lambda c: c.loss,
                 lambda cur, alt: alt.keeps or not cur.keeps)
    return plan


def _upgrade(plan, bank, size_of, limit, value, allowed):
    """Improve `plan` in place while it fits, by marginal reduction in `value` per byte."""
    import heapq
    heap = []

    def push(n):
        cur = plan[n]
        for j, alt in enumerate(bank[n]):
            if value(alt) < value(cur) and alt.cost >= cur.cost and allowed(cur, alt):
                gain = (value(cur) - value(alt)) / max(1, alt.cost - cur.cost)
                heapq.heappush(heap, (-gain, n, j, cur.cost))
    for n in bank:
        push(n)
    current = size_of(plan)
    history = []
    while heap:
        _, n, j, old = heapq.heappop(heap)
        prev = plan[n]
        alt = bank[n][j]
        if prev.cost != old or value(alt) >= value(prev):
            continue
        delta = alt.cost - prev.cost
        if current + delta > limit + 256:
            continue
        plan[n] = alt
        if limit - (current + delta) < 512:
            exact = size_of(plan)
            if exact > limit:
                plan[n] = prev
                continue
            current = exact
        else:
            current += delta
        history.append((n, prev))
        push(n)
    while size_of(plan) > limit:
        n, prev = history.pop()
        plan[n] = prev


def _floor(opt):
    """Share of an edit's energy that an update meant to carry all of it may lose."""
    return 1 - opt.energy + 1e-6


def _mark_keepers(row, opt):
    """Mark the candidates that carry the edit. A small edit is far below 4-bit rounding
    error, so the weight error can't show whether it arrives. The measure is what `auto`
    sends: a low-rank update where one reaches the energy target, else new codes. If the
    codes lose the edit and an update that keeps it takes at most twice the bytes, only
    such updates qualify."""
    exact = [c for c in row if c.lost <= _floor(opt)]
    codes = [c for c in row if c.entry["kind"] in ("grid4", "grid8")]
    auto = min(codes or row, key=lambda c: c.cost)
    if any(c.entry["kind"] == "lowrank" or c.cost <= 2 * auto.cost for c in exact):
        most = _floor(opt)
    else:
        most = max(_floor(opt), 1.10 * auto.lost)
    for c in row:
        c.keeps = c.lost <= most


def _filter(name, candidates, method, max_error, constrained, limited, opt):
    row = [c.estimate(name) for c in candidates if math.isfinite(c.loss)]
    if method == "auto-v2" and row:
        _mark_keepers(row, opt)
    row = [c for c in row if max_error is None or c.error <= max_error]
    if not row:
        raise ConstraintError(f"{name}: no encoding satisfies the requested error limit")
    if method == "auto-v2" and not constrained and max_error is None:
        # Use the error of a fresh quantized copy as the reference quality.
        bound = next((c.error for c in row if c.entry["kind"] in ("q4g", "q8g")), None)
        if bound is not None:
            row = [c for c in row if c.error <= bound * 1.10 + 1e-7]
    if not limited:
        row = [c for c in row if c.keeps] or row
    if method == "lowrank+sparse" and any(c.entry["kind"] == method for c in row):
        return [min((c for c in row if c.entry["kind"] == method), key=lambda c: c.loss)]
    row.sort(key=lambda c: (c.cost, c.loss))
    best, loss = [], math.inf
    for c in row:
        # Under a size limit the cheapest encoding may lose the edit: also keep the
        # cheapest one that carries it, even if its weight error is a little higher.
        if c.loss < loss or (c.keeps and not any(b.keeps for b in best)):
            best.append(c)
            loss = min(loss, c.loss)
    return best


def _folder(model_dir):
    return model_dir if os.path.isdir(model_dir) else os.path.dirname(os.path.abspath(model_dir))


def _eval_inputs(model_dir, text):
    """Token ids of the evaluation prompts. Also called before encoding, so that a
    missing package, tokenizer or prompt file is reported at once."""
    try:
        importlib.import_module("torch")
        from transformers import AutoTokenizer
    except ImportError:
        raise ValueError("--max-kl needs deltapack[torch]") from None
    from .quality import PROMPTS
    folder = _folder(model_dir)
    if text:
        with open(text, encoding="utf-8") as f:
            from itertools import islice
            prompts = list(islice((line.strip() for line in f if line.strip()), 32))
    else:
        prompts = PROMPTS
    if not prompts:
        raise ValueError("evaluation file has no non-empty prompts")
    if not any("token" in f or f.startswith(("vocab.", "merges.")) or f.endswith(".model")
               for f in F.collect(model_dir)):
        raise ValueError(f"{folder} has no tokenizer files, which --max-kl needs")
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    inputs = [tok(p, return_tensors="pt", truncation=True, max_length=128)["input_ids"]
              for p in prompts]
    inputs = [x for x in inputs if x.numel() > 1]
    if not inputs:
        raise ValueError("--max-kl needs a prompt of at least two tokens")
    return inputs


def _evaluate(parent, path, model_dir, text):
    """Teacher-forced KL on the same tokens for both models, one model in RAM."""
    inputs = _eval_inputs(model_dir, text)
    applied = P.Applied(parent, path) if path is not None else parent
    try:
        return _kl(applied, _folder(model_dir), inputs)
    finally:
        if path is not None:
            applied.d.close()


def _vision(name: str) -> bool:
    """A tensor of a multimodal model's image part, which text scores don't use."""
    return any(p in ("visual", "vision_tower", "vision_model", "multi_modal_projector")
               for p in name.split("."))


def _match(tensors: dict, params: dict) -> dict:
    """{tensor name: parameter} for the text model. A multimodal checkpoint calls its weights
    model.language_model.x where the text model has model.x. Exact names go first, so no
    parameter is filled twice; image tensors are left out."""
    from .matter import _find
    found = {}
    for n, e in tensors.items():
        if n in params:
            if tuple(params[n].shape) != tuple(e["shape"]):
                raise ValueError(f"KL model does not match checkpoint at {n}")
            found[n] = params[n]
    taken = {id(p) for p in found.values()}
    for n, e in tensors.items():
        if n in found or _vision(n):
            continue
        p = _find(params, n, e["shape"])
        if p is None or id(p) in taken:
            raise ValueError(f"KL model does not match checkpoint at {n}")
        found[n] = p
        taken.add(id(p))
    return found


def _judge_device(torch, model) -> str:
    """The graphics card if it may be used and the model fits, else the CPU."""
    from . import hw
    want = hw.wanted_device()
    if want == "cpu" or hw.card() is None or not torch.cuda.is_available():
        return "cpu"
    name = "cuda" if want == "auto" else want
    need = sum(p.numel() * p.element_size() for p in model.parameters())
    return name if torch.cuda.mem_get_info(name)[0] > 1.3 * need else "cpu"


def _kl(applied, folder, inputs, start=1):
    """Mean KL per scored token, from `start` on. The first token of a prompt isn't scored: with
    no text before it, any 4-bit copy is far off there (about 9 nats against 0.1 for the others
    on Qwen2.5-0.5B), so a short prompt's mean would be mostly that one token."""
    import torch
    from .matter import open_model
    tokens = sum(x.numel() - start for x in inputs)
    model = open_model(folder, torch.float32)
    device = _judge_device(torch, model)
    model.to(device)
    params = model.state_dict(keep_vars=True)
    covered = set()
    with torch.no_grad():
        # Spool logits so a large vocabulary doesn't multiply memory by prompt count.
        with tempfile.TemporaryFile() as refs:
            for x in inputs:
                np.save(refs, model(x.to(device)).logits[0, start:].cpu().double().log_softmax(-1).numpy())
            refs.seek(0)
            from .torch_backend import tensor
            for n, p in _match(applied.tensors, params).items():
                p.copy_(tensor(applied, n, "cpu", p.dtype))
                covered.add(p.data_ptr())
            missing = [n for n, v in params.items() if v.data_ptr() not in covered]
            if missing:
                raise ValueError(f"KL model missing tensor {missing[0]}")
            total = 0.
            for x in inputs:
                ref = torch.from_numpy(np.load(refs, allow_pickle=False)).double()
                actual = model(x.to(device)).logits[0, start:].cpu().double().log_softmax(-1)
                total += float((ref.exp() * (ref - actual)).sum())
    value = total / tokens
    if not math.isfinite(value):
        raise ValueError("non-finite KL score")
    return max(value, 0.), tokens


def build(base_pack, ft_path, out, target_id, parent_id, method, base_weights,
          opt, log, progress, hess, calib_path, target_size, max_kl, optimize,
          max_error, eval_text):
    limit = parse_size(target_size)
    goal = optimize or ("quality" if limit is not None else "size")
    if method == "auto":
        method = "auto-v2"
    if method in X.RESIDUAL and not base_weights:
        raise ValueError(f"{method} requires matching --base-weights")
    if method not in M.ADVANCED or goal not in ("size", "quality"):
        raise ValueError("adaptive controls need --method auto-v2 or an advanced method")
    if eval_text and max_kl is None:
        raise ValueError("--eval-text requires --max-kl")
    if opt.max_rank < 1 or not 0 < opt.energy <= 1 or not 0 <= opt.outliers <= 1:
        raise ValueError("max rank must be positive, energy in (0,1], outliers in [0,1]")
    for val in (max_kl, max_error):
        if val is not None and (not math.isfinite(val) or val < 0):
            raise ValueError("quality limits must be finite and nonnegative")
    parent = P.Pack(base_pack) if isinstance(base_pack, str) else base_pack
    if max_kl is not None:
        status.step(progress, "Starting PyTorch")
        _eval_inputs(ft_path, eval_text)
    # A KL limit alone must not end in a copy of the whole model: without a size limit,
    # the search stops at the size of the base pack.
    ceiling = limit
    if max_kl is not None and limit is None and goal == "size":
        root = parent
        while isinstance(root, P.Applied):
            root = root.parent
        ceiling = os.path.getsize(root.f.path)
    ft = st.open_model(ft_path)
    src = st.open_model(base_weights) if base_weights else {}
    original = P._digests(src, progress, "Checking the original weights") if src else {}
    expected = parent.meta.get("source_weights_sha256")
    if base_weights and expected and P.root_hash(original) != expected:
        raise P.SourceMismatch("wrong source checkpoint for parent, check --base-weights")
    target = F.collect(ft_path)
    out8 = P.output_names(ft, target) if P.uses_q8(parent) else set()
    files_meta, files = P.delta_files(parent, {n: F.sha(b) for n, b in target.items()}, target)
    fixed = dict(format=P.MDP, base_root_sha256=parent.root, group_size=parent.group,
                 parent_id=parent_id or P._label(parent), target_id=target_id, method=method,
                 encoder="adaptive-1", options=json.dumps(vars(opt)), optimize=goal,
                 created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 weights_name=F.weights_name(ft_path), **files_meta, **P._model_info(ft),
                 **P._calib_info(hess, calib_path))
    if limit is not None:
        fixed["target_bytes"] = str(limit)
    if max_kl is not None:
        fixed["max_kl"] = str(max_kl)
        fixed["kl"] = "0.000000000000e+00"
        fixed["eval_tokens"] = "00000000"
    if max_error is not None:
        fixed["max_error"] = str(max_error)
    names = sorted(set(parent.tensors) | set(ft))
    copies = P.copied_tables(ft, parent)
    root = os.path.dirname(os.path.abspath(out))
    with tempfile.TemporaryDirectory(dir=root, prefix=".deltapack-") as tmp, \
            tempfile.TemporaryFile(dir=tmp) as spool:
        bank, source_hashes = {}, {}

        def one(name, new):
            """The ways to encode one tensor."""
            t = ft[name].get(name) if name in ft else None
            if t is not None:
                source_hashes[name] = P._source_digest(t)
            equal = t is not None and source_hashes[name] == original.get(name)
            exact = method == "auto-v2" and (max_kl is not None or max_error is not None
                                             or goal == "quality")
            if equal and not exact and method != "full" and max_error is None and name in parent.tensors:
                pe = parent.tensors[name]
                row = [Candidate(dict(kind="same", sha256_out=pe["sha256"]), {}, 0., 0.).estimate(name)]
            elif name in copies:                     # its hash depends on the plan: _serialize
                row = [Candidate(dict(kind="copy", of=copies[name], shape=list(t.shape),
                                      sha256_out="0" * 64), {}, 0., 0.).estimate(name)]
            else:
                opts = choices(parent, name, t, src[name].get(name) if name in src else None,
                               out8, opt, method, (hess or {}).get(name), limit is not None, exact, equal)
                row = _filter(name, opts, method, max_error, limit is not None or goal == "quality",
                              limit is not None, opt)
            if goal == "size" and max_kl is None and limit is None:
                row = row[:1]
            elif ceiling is not None:
                # Avoid spooling a multi-GB raw tensor into a small-budget run.
                row = [c for i, c in enumerate(row) if i == 0 or sum(map(len, c.blobs.values())) <= ceiling]
            new[name] = row

        class Bank:
            def __setitem__(self, name, row):
                for c in row:
                    spans = {}
                    for key, data in c.blobs.items():
                        spans[key] = (spool.tell(), len(data))
                        spool.write(data)
                    c.blobs = spans
                bank[name] = row

        sizes = P._sizes(names, ft, parent.tensors)
        gpu.start(sum(sizes.values()), progress)
        P.for_each(names, one, Bank(), progress, "Trying the ways to encode each tensor", sizes,
                   cost=48)
        status.step(progress, "Choosing and checking" if max_kl is None else
                    "Choosing, checking and running the model")
        fixed["source_weights_sha256"] = P.root_hash(source_hashes)

        def size_of(plan):
            return _serialize(fixed, plan, files, spool)[0]

        plan = _allocate(bank, size_of, limit, goal)
        dest = os.path.join(tmp, "trial.mdp")
        size, meta = _serialize(fixed, plan, files, spool, dest)
        if max_kl is not None:
            kl, tokens = _evaluate(parent, dest, ft_path, eval_text)
            smallest = lowest = kl
            if kl > max_kl and goal == "size":
                # Try intermediate budgets before falling back to maximum fidelity.
                # KL need not be monotone so only publish a measured passing trial.
                best = _allocate(bank, size_of, limit or max(ceiling, size), "quality")
                span = size_of(best) - size
                for fraction in (0.125, 0.5, 1.0):
                    if kl <= max_kl or best == plan:
                        break
                    better = (best if fraction == 1.0 else
                              _allocate(bank, size_of, size + int(max(0, span) * fraction), "quality"))
                    if better != plan:
                        plan = better
                        _serialize(fixed, plan, files, spool, dest)
                        kl, tokens = _evaluate(parent, dest, ft_path, eval_text)
                        lowest = min(lowest, kl)
            if kl > max_kl:
                if limit is None and goal == "size":
                    raise ConstraintError(
                        f"quality gate failed: the smallest delta scores KL {smallest:.4g}, and the "
                        f"best one no larger than the base pack scores {lowest:.4g}, above "
                        f"{max_kl:g}. A 4-bit copy of a model has some KL of its own: raise "
                        "--max-kl, or allow a larger file with --target-size")
                raise ConstraintError(f"quality gate failed: KL {kl:.4g} exceeds {max_kl:g}")
            fixed.update(kl=f"{kl:.12e}", eval_tokens=f"{tokens:08d}")
            size, meta = _serialize(fixed, plan, files, spool, dest)
        if limit is not None and size > limit:
            raise ValueError("encoded output exceeds target size")
        if log:
            for n, c in plan.items():
                detail = "" if c.entry["kind"] == "same" else f" relative error {c.error:.6g}"
                log(f"{n} {c.entry['kind']}{detail}")
        trial = P.Applied(parent, dest)
        try:
            trial.verify(progress)
        finally:
            trial.d.close()
        os.replace(dest, out)
    return meta
