"""Build a depth-limited tree using measured directed edges between checkpoints."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import time

from . import api, hub, methods as M, pack as P, st
from .adaptive import ConstraintError, _evaluate, energy, parse_size
from .pick import pick_base
from .status import Within
from .ui import Steps, size


def _measure(paths, target):
    """Time opening and reconstructing on CPU, excluding reference reads and scoring."""
    start = time.perf_counter()
    view = P.open_chain(*map(str, paths))
    elapsed = time.perf_counter() - start
    source = st.open_model(target)
    if set(view.tensors) != set(source):
        raise P.IntegrityError("collection tensor set mismatch")
    diff = norm = 0.
    for name, sf in source.items():
        ref = sf.get(name)
        start = time.perf_counter()
        actual = view.tensor_f32(name) if ref.dtype in st.FLOAT_DTYPES else view.raw(name)
        elapsed += time.perf_counter() - start
        if ref.dtype in st.FLOAT_DTYPES:
            original = st.to_f32(ref)
            if actual.shape != original.shape:
                raise P.IntegrityError(f"{name}: collection shape mismatch")
            diff += energy(actual - original)
            norm += energy(original)
        elif actual != sf.get_bytes(name):
            raise P.IntegrityError(f"{name}: integer tensor changed")
    error = math.sqrt(diff / max(1e-30, norm))
    if not math.isfinite(error):
        raise ValueError("non-finite model error")
    result = dict(load_ms=elapsed * 1000, relative_error=error, root=view.root)
    while isinstance(view, P.Applied):
        view.d.close()
        view = view.parent
    view.f.close()
    return result


def collection(models, out, *, root=None, max_depth=3, max_chain_bytes=None,
               max_load_ms=None, max_error=None, max_kl=None, eval_text=None,
               opt=None, quiet=False):
    """Return the manifest and atomically publish one base and one delta per other model.

    Use a model argument or its zero-based index as root. By default sample rows
    to select a root, then greedily buy the smallest feasible next delta. Time
    and error limits apply to the full chain, including the base.
    """
    models = list(map(os.fspath, models))
    if len(set(models)) != len(models) or len(models) < 2:
        raise ValueError("provide at least two distinct checkpoints")
    if type(max_depth) is not int or not 1 <= max_depth <= P.MAX_LAYERS:
        raise ValueError(f"max_depth must be between 1 and {P.MAX_LAYERS}")
    for value in (max_load_ms, max_error, max_kl):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError("collection limits must be finite and nonnegative")
    if eval_text and max_kl is None:
        raise ValueError("eval_text requires max_kl")
    cap = parse_size(max_chain_bytes)
    out = Path(out).absolute()
    if os.path.lexists(out):
        raise FileExistsError(f"{out} already exists, choose a new collection directory")
    opt = opt or M.Options()
    with Steps(None, quiet) as go:
        result = _collection(go, models, out, root, max_depth, cap, max_load_ms, max_error,
                             max_kl, eval_text, opt, None if quiet else api.say)
        go.done(f"{out}  {size(result['total_bytes'])}, {len(models)} models")
    return result


def _collection(go, models, out, root, max_depth, cap, max_load_ms, max_error, max_kl, eval_text,
                opt, log):
    go.step("Getting the models", still=True)
    paths = [hub.model(m, log) for m in models]
    if root is None:
        chosen = pick_base(paths, opt, log=None, progress=go)["recommended_base"]
        root = paths.index(chosen)
    elif not isinstance(root, int):
        root = models.index(os.fspath(root))
    if not 0 <= root < len(models):
        raise ValueError("root index out of range")

    names = [api._name(m) for m in models]
    if len(set(names)) < len(names):
        names = [f"{n} ({i})" for i, n in enumerate(names)]
    nodes, best = {}, {}
    remaining = set(range(len(models))) - {root}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".deltapack-") as tmp:
        work = Path(tmp) / "packs"
        work.mkdir()

        def assess(i, parent, path, meta):
            below = nodes[parent]["chain"] if parent is not None else []
            length = path.stat().st_size
            chain_bytes = length + (nodes[parent]["chain_bytes"] if parent is not None else 0)
            if cap is not None and chain_bytes > cap:
                raise ConstraintError(f"chain needs {chain_bytes} bytes, limit {cap}")
            chain = below + [path.name]
            metrics = _measure([work / name for name in chain], paths[i])
            for key, limit in (("relative_error", max_error), ("load_ms", max_load_ms)):
                if limit is not None and metrics[key] > limit:
                    raise ConstraintError(f"{key} {metrics[key]:.6g} exceeds {limit}")
            if max_kl is not None:
                if parent is None:
                    kl, tokens = _evaluate(P.Pack(str(path)), None, paths[i], eval_text)
                else:
                    kl, tokens = float(meta["kl"]), int(meta["eval_tokens"])
                if kl > max_kl:
                    raise ConstraintError(f"KL {kl:.8g} exceeds {max_kl:g}")
                metrics.update(kl=kl, eval_tokens=tokens)
            return dict(index=i, model=api._ref(models[i]), parent=parent, depth=len(below),
                        chain=chain, bytes=length, chain_bytes=chain_bytes, **metrics)

        base = work / f"{root:03d}.mbp"
        part = Within(go, names[root])
        meta = P.pack_base(paths[root], str(base), source=api._ref(models[root]), output_bits=8,
                           progress=part)
        P.Pack(str(base)).verify(part)
        part.step("Measuring")
        nodes[root] = assess(root, None, base, meta)
        last = root
        failures = {}
        while remaining:
            if nodes[last]["depth"] < max_depth:
                parent = P.open_chain(*(str(work / f) for f in nodes[last]["chain"]))
                for i in sorted(remaining):
                    trial = work / f"{last:03d}-{i:03d}.mdp"
                    part = Within(go, f"{names[i]} on {names[last]}")
                    try:
                        meta = P.pack_delta(parent, paths[i], str(trial), api._ref(models[i]),
                                            method="auto-v2", base_weights=paths[last],
                                            opt=opt, max_kl=max_kl, eval_text=eval_text,
                                            progress=part)
                        part.step("Measuring")
                        node = assess(i, last, trial, meta)
                    except ConstraintError as e:
                        failures[i] = str(e)
                        trial.unlink(missing_ok=True)
                        continue
                    score = (node["bytes"], node["chain_bytes"], node["depth"], last)
                    if i in best and best[i][0] <= score:
                        trial.unlink()
                        continue
                    if i in best:
                        best[i][1].unlink()
                    best[i] = (score, trial, node)
                del parent
            if not best:
                reasons = ", ".join(f"{names[i]}: {failures.get(i, 'depth limit')}"
                                    for i in sorted(remaining))
                raise ConstraintError(f"no feasible collection plan found for {reasons}")
            last = min(best, key=lambda j: (best[j][0], j))
            _, path, node = best.pop(last)
            final = work / f"{last:03d}.mdp"
            path.rename(final)
            node["chain"][-1] = final.name
            nodes[last] = node
            remaining.remove(last)
            if log:
                log(f"{names[last]} goes on {names[node['parent']]}: {size(node['bytes'])}")
        result = dict(format="deltapack-collection-1", root=root, max_depth=max_depth,
                      max_chain_bytes=cap, max_load_ms=max_load_ms, max_error=max_error,
                      max_kl=max_kl, total_bytes=sum(n["bytes"] for n in nodes.values()),
                      models=[nodes[i] for i in range(len(models))])
        (work / "collection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        work.rename(out)
    return result


def open_collection(folder, index):
    """Open and verify a collection member by its input index."""
    folder = Path(folder).resolve()
    manifest = json.loads((folder / "collection.json").read_text(encoding="utf-8"))
    if manifest["format"] != "deltapack-collection-1" or not 0 <= index < len(manifest["models"]):
        raise ValueError("invalid collection or index")
    node = manifest["models"][index]
    paths = [(folder / f).resolve() for f in node["chain"]]
    if not paths or len(paths) > P.MAX_LAYERS + 1 or any(p.parent != folder for p in paths):
        raise ValueError("invalid collection chain")
    view = P.open_chain(*map(str, paths))
    if view.root != node["root"]:
        raise P.IntegrityError("collection root mismatch")
    view.verify()
    return view
