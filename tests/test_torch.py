"""Integration tests with a tiny real Qwen2 model (skipped without torch)."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from modeldelta import methods as M  # noqa: E402
from modeldelta import pack as P  # noqa: E402
from modeldelta import st  # noqa: E402
from conftest import bf16  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    cfg = transformers.Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, tie_word_embeddings=True)
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    base = {k: v.detach().numpy().astype(np.float32) for k, v in model.state_dict().items()
            if k != "lm_head.weight"}
    rng = np.random.default_rng(0)
    ft = {}
    for k, w in base.items():
        if w.ndim == 2 and "embed" not in k:
            upd = (rng.standard_normal((w.shape[0], 2)) @ rng.standard_normal((2, w.shape[1])))
            ft[k] = w + (upd * 0.05 * np.abs(w).mean() / np.abs(upd).mean()).astype(np.float32)
        else:
            ft[k] = w
    for name, ws in (("base", base), ("ft", ft)):
        os.makedirs(d / name)
        st.write(str(d / name / "model.safetensors"), {k: bf16(v) for k, v in ws.items()})
        cfg.save_pretrained(d / name)
    return d, cfg


def test_peft_export_matches_our_delta(tiny, tmp_path):
    from peft import PeftModel
    from modeldelta.export import export_lora
    from modeldelta import tlm
    d, cfg = tiny
    bp, dp = str(tmp_path / "b.mbp"), str(tmp_path / "d.mdp")
    P.pack_base(str(d / "base"), bp)
    P.pack_delta(bp, str(d / "ft"), dp, method="lowrank", base_weights=str(d / "base"))
    info = export_lora(dp, str(tmp_path / "lora"))
    assert info["modules"] == 14 and not info["skipped"]
    # ours: fp base + decoded U·V
    base_w = tlm.weights_from_safetensors(str(d / "base"))
    meta = json.loads(st.SafeFile(dp).metadata["tensors"])
    ours = dict(base_w)
    sf = st.SafeFile(dp)
    for n, tm in meta.items():
        if tm["kind"] == "lowrank":
            streams = {k: sf.get_bytes(f"{n}::d::{k}") for k in tm["streams"]}
            ours[n] = base_w[n] + M.decode("lowrank", streams, tm["shape"], tm["delta_meta"])
    x = torch.tensor([[1, 5, 9, 33, 70, 2]])
    m1 = tlm.build_model(str(d / "base")); tlm.set_weights(m1, ours)
    m2 = tlm.build_model(str(d / "base")); tlm.set_weights(m2, base_w)
    peft_model = PeftModel.from_pretrained(m2, str(tmp_path / "lora")).eval()
    with torch.no_grad():
        a, b = m1(x).logits, peft_model(x).logits
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()


def test_export_refuses_non_lowrank(tiny, tmp_path):
    from modeldelta.export import export_lora
    d, _ = tiny
    bp, dp = str(tmp_path / "b.mbp"), str(tmp_path / "d.mdp")
    P.pack_base(str(d / "base"), bp)
    P.pack_delta(bp, str(d / "ft"), dp, method="sign1", base_weights=str(d / "base"))
    with pytest.raises(ValueError, match="not lowrank"):
        export_lora(dp, str(tmp_path / "lora"))
