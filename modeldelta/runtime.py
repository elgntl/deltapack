"""Serving runtime prototype (CPU, torch). SPEC §6.

Patch mode   activate(delta): decode + verify every touched tensor into a
             staging area first (phase 1, no effect on serving), then copy
             them into the live weights in one short critical section
             (phase 2, the only pause). Rollback restores touched tensors
             from the memory-mapped base pack; no second model copy.
Adapter mode load_adapter(name, delta): unmerged deltas stay resident next to
             the one shared base; forward hooks add each request's own delta,
             so one batch can mix fine-tunes and switching costs nothing.

This prototype runs dequantized weights in fp32 on CPU; real deployments use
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


class Runtime:
    def __init__(self, base_pack: str, cfg_dir: str):
        import torch
        self.torch = torch
        self.base = P.Pack(base_pack)
        self.model = tlm.build_model(cfg_dir)
        tlm.set_weights(self.model, tlm.weights_from_pack(base_pack))
        self.params = dict(self.model.named_parameters())
        self.lock = threading.Lock()
        self.patched: dict[str, str] = {}      # tensor -> delta it came from
        self.active_patch: str | None = None
        self.adapters: dict[str, dict] = {}    # name -> {module_name: (kind, tensors)}
        self.adapter_bytes: dict[str, int] = {}
        self._route: list[str | None] | None = None
        self._hooks = []
        self._install_hooks()

    # ------------------------------------------------------------ patch mode

    def _decode_delta(self, delta_path: str):
        """Phase 1: decode and verify, return {tensor: torch fp32}. No side effects."""
        d = st.SafeFile(delta_path)
        m = d.metadata
        if m.get("format") != P.MDP or m.get("base_root_sha256") != self.base.root:
            raise P.IntegrityError("delta does not belong to this base pack")
        g = self.base.group
        out = {}
        for name, tm in json.loads(m["tensors"]).items():
            kind = tm["kind"]
            if kind in ("same", "deleted"):
                continue
            if kind == "grid4":
                streams = {k: d.get_bytes(f"{name}::{k}")
                           for k in ("mask", "vals", "esc_idx", "esc_scale", "esc_codes")}
                if M.stream_hash(streams) != tm["payload_sha256"]:
                    raise P.IntegrityError(f"{name}: payload hash mismatch")
                q, s = Q.grid_apply(*self.base.q4g(name), streams, g)
                if Q.digest_q4g(tm["shape"], q, s, g) != tm["sha256_out"]:
                    raise P.IntegrityError(f"{name}: output hash mismatch")
                w = Q.dequant(q, s, g).reshape(tm["shape"])
            elif kind in M.UNMERGED:
                streams = {k: d.get_bytes(f"{name}::d::{k}") for k in tm["streams"]}
                if M.stream_hash(streams) != tm["payload_sha256"]:
                    raise P.IntegrityError(f"{name}: payload hash mismatch")
                w = M.materialize(*self.base.q4g(name), g,
                                  M.decode(kind, streams, Q.mat(tm["shape"]),
                                           tm["delta_meta"])).reshape(tm["shape"])
            else:
                raise ValueError(f"{name}: kind {kind} not supported in patch mode")
            if name not in self.params:
                raise ValueError(f"{name}: not a parameter of this model")
            out[name] = self.torch.from_numpy(np.ascontiguousarray(w, np.float32))
        return out

    def _base_tensor(self, name):
        return self.torch.from_numpy(np.ascontiguousarray(self.base.tensor_f16(name), np.float32))

    def activate(self, delta_path: str) -> dict:
        """Swap to a fine-tune in patch mode. Returns timings in ms."""
        t0 = time.perf_counter()
        staged = self._decode_delta(delta_path)                    # phase 1
        # tensors the previous patch touched but this one does not → back to base
        for name in set(self.patched) - set(staged):
            staged[name] = self._base_tensor(name)
        t1 = time.perf_counter()
        with self.lock, self.torch.no_grad():                      # phase 2: the pause
            for name, w in staged.items():
                self.params[name].copy_(w)
        t2 = time.perf_counter()
        self.patched = {n: delta_path for n in staged}
        self.active_patch = delta_path
        return {"stage_ms": 1e3 * (t1 - t0), "pause_ms": 1e3 * (t2 - t1),
                "tensors": len(staged)}

    def rollback(self) -> dict:
        t0 = time.perf_counter()
        staged = {n: self._base_tensor(n) for n in self.patched}
        t1 = time.perf_counter()
        with self.lock, self.torch.no_grad():
            for name, w in staged.items():
                self.params[name].copy_(w)
        t2 = time.perf_counter()
        self.patched, self.active_patch = {}, None
        return {"stage_ms": 1e3 * (t1 - t0), "pause_ms": 1e3 * (t2 - t1)}

    # ---------------------------------------------------------- adapter mode

    def load_adapter(self, name: str, delta_path: str) -> int:
        """Keep an unmerged (lowrank / sign1) delta resident. Returns bytes held."""
        d = st.SafeFile(delta_path)
        m = d.metadata
        if m.get("base_root_sha256") != self.base.root:
            raise P.IntegrityError("adapter does not belong to this base pack")
        mods, nbytes = {}, 0
        for tname, tm in json.loads(m["tensors"]).items():
            if tm["kind"] in ("same", "deleted"):
                continue
            if tm["kind"] not in M.UNMERGED:
                raise ValueError(f"{tname}: {tm['kind']} cannot be served as an adapter")
            streams = {k: d.get_bytes(f"{tname}::d::{k}") for k in tm["streams"]}
            if M.stream_hash(streams) != tm["payload_sha256"]:
                raise P.IntegrityError(f"{tname}: payload hash mismatch")
            mod = tname[: -len(".weight")]
            if tm["kind"] == "lowrank":
                mm, n = Q.mat(tm["shape"])
                r = int(tm["delta_meta"]["rank"])
                u = self.torch.from_numpy(np.frombuffer(streams["U"], "<f2").reshape(mm, r).astype(np.float32))
                v = self.torch.from_numpy(np.frombuffer(streams["V"], "<f2").reshape(r, n).astype(np.float32))
                mods[mod] = ("lowrank", (u, v))
                nbytes += len(streams["U"]) + len(streams["V"])
            else:  # sign1: prototype keeps the dense Δ̂ (a real kernel keeps the bits)
                dh = M.decode("sign1", streams, Q.mat(tm["shape"]), tm["delta_meta"])
                mods[mod] = ("dense", (self.torch.from_numpy(dh),))
                nbytes += sum(len(v) for v in streams.values())
        self.adapters[name] = mods
        self.adapter_bytes[name] = nbytes
        return nbytes

    def unload_adapter(self, name: str):
        self.adapters.pop(name, None)
        self.adapter_bytes.pop(name, None)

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
            for ad in set(r for r in route if r):
                entry = self.adapters[ad].get(mod_name)
                if entry is None:
                    continue
                rows = [i for i, r in enumerate(route) if r == ad]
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
        """Per batch row: adapter name, or None for the plain base."""
        for a in adapters:
            if a is not None and a not in self.adapters:
                raise KeyError(f"adapter {a} not loaded")
        self._route = list(adapters)
        try:
            yield
        finally:
            self._route = None

    def logits(self, ids, adapters=None):
        x = self.torch.as_tensor(ids)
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
