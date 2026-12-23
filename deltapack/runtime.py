"""Serving runtime prototype (torch). SPEC §6.

Patch mode   activate(*deltas): the live weights become base + deltas applied as
             a chain (e.g. base -> instruct -> abliterated). Every touched tensor
             is decoded and verified first (phase 1, no effect on serving), then
             copied in one short critical section (phase 2, the only pause).
             push(delta) / pop() add or remove the top of the chain; rollback()
             returns to the base. Restores read the memory-mapped packs; there is
             no second model copy.
Adapter mode load_adapter(name, delta): unmerged deltas stay resident next to the
             one shared model; forward hooks add each request's deltas. An adapter
             can sit on another adapter (its delta was packed on that chain);
             a request then gets the whole stack, bottom first.

Every delta is bound to the exact model state it was packed for (its
base_root_sha256): an adapter only serves over the current patch state, or over
another loaded adapter whose output root matches.

This prototype runs dequantized weights in fp32 on the chosen device; real deployments use
4-bit kernels and batched multi-LoRA kernels (Punica / S-LoRA / vLLM).
"""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager

import numpy as np

from . import methods as M
from . import pack as P
from . import quant as Q
from . import st
from . import tlm
from . import torch_backend as TB


class Runtime:
    def __init__(self, base_pack, cfg_dir: str, device="cpu"):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.base = P.Pack(base_pack) if isinstance(base_pack, str) else base_pack
        self.model = tlm.build_model(cfg_dir)
        self.model.to(self.device)
        params = self.model.state_dict(keep_vars=True)
        with torch.no_grad():
            for name in self.base.tensors:
                if name not in params:
                    raise ValueError(f"unknown base parameter {name}")
                entry = self.base.tensors[name]
                if tuple(params[name].shape) != tuple(entry["shape"]):
                    raise ValueError(f"{name}: shape does not fit the live model")
                if isinstance(self.base, P.Pack) and self.base.digest(name) != entry["sha256"]:
                    raise P.IntegrityError(f"tensor {name}: hash mismatch")
                params[name].copy_(TB.tensor(self.base, name, self.device, params[name].dtype))
        missing = set(params) - set(self.base.tensors) - {"lm_head.weight"}
        if missing:
            raise ValueError(f"missing base parameters {sorted(missing)[:5]}")
        self.params = dict(self.model.named_parameters())
        self.lock = threading.Lock()
        self.chain: list[str] = []             # active patch deltas, bottom first
        self.view = self.base                  # base + chain, lazily
        self.patched: set[str] = set()         # tensors that differ from the base
        self.adapters: dict[str, dict] = {}    # name -> {module_name: (kind, tensors)}
        self.adapter_roots: dict[str, tuple[str, str]] = {}  # name -> (base root, out root)
        self.adapter_bytes: dict[str, int] = {}
        self._route: list[tuple] | None = None
        self._hooks = []
        self._install_hooks()

    @property
    def root(self) -> str:
        """Root hash of the model the live weights currently are."""
        return self.view.root

    @property
    def active_patch(self):
        return self.chain[-1] if self.chain else None

    # ------------------------------------------------------------ patch mode

    def activate(self, *deltas: str) -> dict:
        """Make the live weights base + deltas (a chain, in order), with one pause.
        activate() with no deltas is a rollback. Returns timings in ms."""
        t0 = time.perf_counter()
        view, touched = self.base, set()
        for d in deltas:                                           # phase 1
            view = P.Applied(view, d)
            for name, tm in view.dtensors.items():
                if tm["kind"] == "same":
                    continue
                if tm["kind"] == "deleted" or name not in self.params:
                    raise ValueError(f"{name}: {tm['kind']} cannot be patched into this model")
                touched.add(name)
        staged = {}
        for name in touched | self.patched:
            w = TB.tensor(view, name, self.device, self.params[name].dtype)
            if tuple(w.shape) != tuple(self.params[name].shape):
                raise ValueError(f"{name}: shape {w.shape} does not fit the live model")
            staged[name] = w
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        with self.lock, self.torch.no_grad():                      # phase 2: the pause
            for name, w in staged.items():
                self.params[name].copy_(w)
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
        t2 = time.perf_counter()
        self.chain, self.view, self.patched = list(deltas), view, touched
        return {"stage_ms": 1e3 * (t1 - t0), "pause_ms": 1e3 * (t2 - t1),
                "tensors": len(staged), "root": view.root}

    def push(self, delta: str) -> dict:
        """Patch one more delta on top of the active chain."""
        return self.activate(*self.chain, delta)

    def pop(self) -> dict:
        """Remove the top delta of the active chain."""
        if not self.chain:
            raise ValueError("no active patch")
        return self.activate(*self.chain[:-1])

    def rollback(self) -> dict:
        return self.activate()

    # ---------------------------------------------------------- adapter mode

    def load_adapter(self, name: str, delta_path: str) -> int:
        """Keep an unmerged (lowrank / sign1) delta resident. Its parent must be the
        current model state or another loaded adapter. Returns bytes held."""
        d = st.SafeFile(delta_path)
        m = d.metadata
        if m.get("format") != P.MDP:
            raise st.FormatError(f"{delta_path}: not an {P.MDP} pack")
        known = {self.root} | {out for _, out in self.adapter_roots.values()}
        if m.get("base_root_sha256") not in known:
            raise P.IntegrityError("adapter does not belong to this model or a loaded adapter")
        mods, nbytes = {}, 0
        for tname, tm in json.loads(m["tensors"]).items():
            if tm["kind"] in ("same", "deleted"):
                continue
            if tm["kind"] not in M.UNMERGED:
                raise ValueError(f"{tname}: {tm['kind']} cannot be served as an adapter "
                                 "(patch it with activate/push instead)")
            streams = {k: d.get_bytes(f"{tname}::d::{k}") for k in tm["streams"]}
            if M.stream_hash(streams) != tm["payload_sha256"]:
                raise P.IntegrityError(f"{tname}: payload hash mismatch")
            mod = tname[: -len(".weight")]
            if tm["kind"] == "lowrank":
                mm, n = Q.mat(tm["shape"])
                r = int(tm["delta_meta"]["rank"])
                u = self.torch.from_numpy(np.frombuffer(streams["U"], "<f2").reshape(mm, r).astype(np.float32))
                v = self.torch.from_numpy(np.frombuffer(streams["V"], "<f2").reshape(r, n).astype(np.float32))
                mods[mod] = ("lowrank", (u.to(self.device), v.to(self.device)))
                nbytes += len(streams["U"]) + len(streams["V"])
            else:  # Prototype keeps a dense update for non-LoRA adapters.
                dh = TB._layer(self.torch, tm["kind"], streams, Q.mat(tm["shape"]),
                               tm["delta_meta"], self.device)
                mods[mod] = ("dense", (dh,))
                nbytes += sum(len(v) for v in streams.values())
        self.adapters[name] = mods
        self.adapter_roots[name] = (m["base_root_sha256"], m["root_sha256_out"])
        self.adapter_bytes[name] = nbytes
        return nbytes

    def unload_adapter(self, name: str):
        self.adapters.pop(name, None)
        self.adapter_roots.pop(name, None)
        self.adapter_bytes.pop(name, None)

    def stack_for(self, name: str) -> tuple:
        """The adapters a request for `name` needs, bottom first: follow parents down
        to the current model state."""
        stack = [name]
        while self.adapter_roots[stack[0]][0] != self.root:
            want = self.adapter_roots[stack[0]][0]
            parents = [a for a, (_, out) in self.adapter_roots.items() if out == want]
            if not parents:
                raise P.IntegrityError(f"adapter {name}: its chain does not reach the "
                                       "current model state")
            if len(stack) > P.MAX_LAYERS:
                raise P.IntegrityError(f"adapter {name}: chain too deep")
            stack.insert(0, parents[0])
        return tuple(stack)

    def _check_stack(self, stack) -> tuple:
        root = self.root
        for a in stack:
            if a not in self.adapters:
                raise KeyError(f"adapter {a} not loaded")
            if self.adapter_roots[a][0] != root:
                raise P.IntegrityError(f"adapter {a} does not sit on the state below it")
            root = self.adapter_roots[a][1]
        return tuple(stack)

    def _install_hooks(self):
        for mod_name, mod in self.model.named_modules():
            if isinstance(mod, self.torch.nn.Linear):
                self._hooks.append(mod.register_forward_hook(self._make_hook(mod_name)))

    def _make_hook(self, mod_name):
        def hook(module, inp, out):
            route = self._route
            if not route:
                return None
            x = inp[0]
            add = None
            for ad in sorted({a for s in route for a in s}):
                entry = self.adapters[ad].get(mod_name)
                if entry is None:
                    continue
                rows = [i for i, s in enumerate(route) if ad in s]
                xr = x[rows]
                if entry[0] == "lowrank":
                    u, v = entry[1]
                    y = (xr @ v.T) @ u.T
                else:
                    y = xr @ entry[1][0].T
                if add is None:
                    add = self.torch.zeros_like(out)
                add[rows] += y
            return out if add is None else out + add
        return hook

    @contextmanager
    def route(self, adapters: list):
        """Per batch row: None (the current model), an adapter name (with its parents),
        or an explicit stack [bottom, ..., top]."""
        stacks = []
        for a in adapters:
            if a is None:
                stacks.append(())
            elif isinstance(a, str):
                if a not in self.adapters:
                    raise KeyError(f"adapter {a} not loaded")
                stacks.append(self._check_stack(self.stack_for(a)))
            else:
                stacks.append(self._check_stack(a))
        self._route = stacks
        try:
            yield
        finally:
            self._route = None

    def logits(self, ids, adapters=None):
        x = self.torch.as_tensor(ids, device=self.device)
        with self.torch.no_grad(), self.lock:
            if adapters is None:
                return self.model(x).logits
            with self.route(adapters):
                return self.model(x).logits

    def memory_report(self) -> dict:
        base = sum(p.numel() for p in self.model.parameters())
        return {"base_params": int(base),
                "base_bytes_at_4bit": int(base // 2),
                "adapters": dict(self.adapter_bytes),
                "adapters_total_bytes": int(sum(self.adapter_bytes.values()))}
