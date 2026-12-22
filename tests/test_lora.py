"""Delta packs straight from PEFT LoRA adapters."""
import json
import os

import numpy as np
import pytest

import deltapack as dp
from deltapack import lora
from deltapack import pack as P
from deltapack import quant as Q
from deltapack import st

from conftest import make_base, save


def _adapter(path, mods, cfg=None, saved=None):
    os.makedirs(path, exist_ok=True)
    t = {}
    for name, (A, B) in mods.items():
        stem = "base_model.model." + name[: -len(".weight")]
        t[stem + ".lora_A.weight"] = A.astype(np.float32)
        t[stem + ".lora_B.weight"] = B.astype(np.float32)
    for name, w in (saved or {}).items():
        mod, leaf = name.rsplit(".", 1)
        t[f"base_model.model.{mod}.modules_to_save.{leaf}"] = w.astype(np.float32)
    st.write(str(path / "adapter_model.safetensors"), t)
    c = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "bias": "none",
         "base_model_name_or_path": "B", **(cfg or {})}
    (path / "adapter_config.json").write_text(json.dumps(c))
    (path / "tokenizer.json").write_text('{"v": 2}')
    (path / "eval_results.json").write_text('{}')
    return str(path)


@pytest.fixture
def base(tmp_path):
    rng = np.random.default_rng(7)
    B = make_base(rng)
    d = tmp_path / "B"
    os.makedirs(d)
    save(d / "model.safetensors", B)
    (d / "tokenizer.json").write_text('{"v": 1}')
    P.pack_base(str(d), str(tmp_path / "b.mbp"))
    return tmp_path, rng


def test_adapter_is_stored_exactly(base):
    t, rng = base
    up = (rng.standard_normal((4, 128)) * 0.1, rng.standard_normal((256, 4)) * 0.1)
    down = (rng.standard_normal((2, 256)) * 0.1, rng.standard_normal((128, 2)) * 0.1)
    a = _adapter(t / "A", {"layers.0.mlp.up.weight": up, "layers.0.mlp.down.weight": down},
                 {"rank_pattern": {"down": 2}, "alpha_pattern": {"down": 6}})
    lora.pack_lora(str(t / "b.mbp"), a, str(t / "a.mdp"), parent_id="B")
    P.verify_delta(str(t / "a.mdp"))
    v = P.Applied(str(t / "b.mbp"), str(t / "a.mdp"))
    v.verify()
    for name, (A, B), scale in (("layers.0.mlp.up.weight", up, 8 / 4),
                                ("layers.0.mlp.down.weight", down, 6 / 2)):
        true = scale * B @ A
        got = v.delta_f32(name).reshape(true.shape)
        assert np.linalg.norm(got - true) / np.linalg.norm(true) < 2e-3
        want = P.Pack(str(t / "b.mbp")).tensor_f32(name) + got
        assert np.allclose(v.tensor_f32(name), want, atol=2e-3)
    kinds = {n: e["kind"] for n, e in v.dtensors.items()}
    assert kinds["layers.0.attn.q.weight"] == "same"
    assert set(v.files) == {"tokenizer.json"}          # eval_results.json is not a model file
    assert v.file_bytes("tokenizer.json") == b'{"v": 2}'


def test_rslora_raw_targets_and_modules_to_save(base):
    t, rng = base
    emb_new = rng.standard_normal((100, 128)).astype(np.float32) * 0.02
    odd = (rng.standard_normal((4, 40)) * 0.1, rng.standard_normal((16, 4)) * 0.1)
    a = _adapter(t / "A", {"odd.weight": odd}, {"use_rslora": True},
                 saved={"embed.weight": emb_new, "layers.0.attn.q.weight":
                        rng.standard_normal((128, 128)).astype(np.float32) * 0.05})
    lora.pack_lora(str(t / "b.mbp"), a, str(t / "a.mdp"))
    v = P.Applied(str(t / "b.mbp"), str(t / "a.mdp"))
    v.verify()
    base_odd = P.Pack(str(t / "b.mbp")).tensor_f32("odd.weight")  # raw: materialized
    true = base_odd + (8 / 2) * odd[1] @ odd[0]
    assert np.allclose(v.tensor_f32("odd.weight"), true, atol=0.02)
    assert v.dtensors["layers.0.attn.q.weight"]["kind"] == "grid4"


def test_refusals(base):
    t, rng = base
    m = {"layers.0.mlp.up.weight": (np.zeros((4, 128)), np.zeros((256, 4)))}
    with pytest.raises(ValueError, match="DoRA"):
        lora.pack_lora(str(t / "b.mbp"), _adapter(t / "D", m, {"use_dora": True}), str(t / "x.mdp"))
    bad = {"model.not_here.weight": (np.zeros((4, 128)), np.zeros((256, 4)))}
    with pytest.raises(ValueError, match="different model"):
        lora.pack_lora(str(t / "b.mbp"), _adapter(t / "M", bad), str(t / "y.mdp"))
    assert not os.path.exists(t / "y.mdp")


def test_make_detects_adapters(base, monkeypatch, capsys):
    t, rng = base
    monkeypatch.chdir(t)
    up = (rng.standard_normal((4, 128)) * 0.1, rng.standard_normal((256, 4)) * 0.1)
    a = _adapter(t / "my-lora", {"layers.0.mlp.up.weight": up})
    out = dp.make("b.mbp", a, quiet=True)
    assert out == "my-lora.mdp"
    assert st.SafeFile(out).metadata["method"] == "lora"
    # stacks on a chain like any delta
    a2 = _adapter(t / "second", {"layers.0.mlp.up.weight": up})
    dp.make("b.mbp", a2, on=("my-lora.mdp",), quiet=True)
    v = dp.open("b.mbp", "my-lora.mdp", "second.mdp")
    v.verify()
    assert len(P.layers_of(v.tensors["layers.0.mlp.up.weight"])) == 2
