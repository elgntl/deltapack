"""Export a delta's lowrank tensors as a standard PEFT LoRA adapter folder,
so existing multi-adapter servers (vLLM, LoRAX, PEFT) can serve it on top of
the base model. Mapping: lora_A = V [r, in], lora_B = U [out, r], alpha = r
(scaling 1), per-module ranks via rank_pattern/alpha_pattern.

Only `lowrank` (and unchanged) tensors can be expressed as LoRA; anything
else is refused unless allow_partial, and listed in the result.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import methods as M
from . import quant as Q
from . import st


def export_lora(delta_path: str, out_dir: str, base_model: str = "",
                allow_partial: bool = False) -> dict:
    d = st.SafeFile(delta_path)
    meta = d.metadata
    tmeta = json.loads(meta["tensors"])
    tensors, ranks, skipped = {}, {}, []
    for name, tm in sorted(tmeta.items()):
        kind = tm["kind"]
        if kind in ("same", "deleted"):
            continue
        if kind != "lowrank" or not name.endswith(".weight"):
            skipped.append(f"{name} ({kind})")
            continue
        streams = {k: d.get_bytes(f"{name}::d::{k}") for k in tm["streams"]}
        if M.stream_hash(streams) != tm["payload_sha256"]:
            raise ValueError(f"{name}: payload hash mismatch")
        shape = tm["shape"]
        m, n = Q.mat(shape)
        r = int(tm["delta_meta"]["rank"])
        u = np.frombuffer(streams["U"], "<f2").reshape(m, r)
        v = np.frombuffer(streams["V"], "<f2").reshape(r, n)
        if len(shape) > 2:  # conv: PEFT LoRA is Conv(in->r, kernel) then Conv(r->out, 1x1)
            v = v.reshape(r, *shape[1:])
            u = u.reshape(m, r, *([1] * (len(shape) - 2)))
        module = name[: -len(".weight")]
        tensors[f"base_model.model.{module}.lora_A.weight"] = v.copy()
        tensors[f"base_model.model.{module}.lora_B.weight"] = u.copy()
        ranks[module] = r
    if skipped and not allow_partial:
        raise ValueError(f"{len(skipped)} tensors are not lowrank and cannot be a LoRA "
                         f"(e.g. {skipped[:3]}); repack with --method lowrank or pass --allow-partial")
    if not ranks:
        raise ValueError("no lowrank tensors to export")
    os.makedirs(out_dir, exist_ok=True)
    st.write(os.path.join(out_dir, "adapter_model.safetensors"), tensors,
             {"format": "pt"})
    r_max = max(ranks.values())
    cfg = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model,
        "r": r_max, "lora_alpha": r_max, "lora_dropout": 0.0, "bias": "none",
        "fan_in_fan_out": False, "init_lora_weights": True,
        "target_modules": sorted({m.split(".")[-1] for m in ranks}),
        "rank_pattern": {m: r for m, r in ranks.items()},
        "alpha_pattern": {m: r for m, r in ranks.items()},
        "model_delta": {"delta_root_sha256_out": meta.get("root_sha256_out"),
                        "base_root_sha256": meta.get("base_root_sha256")},
    }
    with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    return {"modules": len(ranks), "max_rank": r_max, "skipped": skipped}
