"""Integration tests with a tiny real Qwen2 model (skipped without torch)."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from deltapack import methods as M  # noqa: E402
from deltapack import pack as P  # noqa: E402
from deltapack import st  # noqa: E402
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
    PeftModel = pytest.importorskip("peft").PeftModel
    from deltapack.export import export_lora
    from deltapack import tlm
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
    from deltapack.export import export_lora
    d, _ = tiny
    bp, dp = str(tmp_path / "b.mbp"), str(tmp_path / "d.mdp")
    P.pack_base(str(d / "base"), bp)
    P.pack_delta(bp, str(d / "ft"), dp, method="sign1", base_weights=str(d / "base"))
    with pytest.raises(ValueError, match="not lowrank"):
        export_lora(dp, str(tmp_path / "lora"))


def _variant(d, tmp_path, scale, seed):
    """Another fine-tune of the tiny base, as a safetensors dir."""
    rng = np.random.default_rng(seed)
    base = st.open_model(str(d / "base"))
    ws = {}
    for k in base:
        w = st.to_f32(base[k].get(k))
        if w.ndim == 2 and "embed" not in k:
            upd = rng.standard_normal((w.shape[0], 2)) @ rng.standard_normal((2, w.shape[1]))
            w = w + (upd * scale * np.abs(w).mean() / np.abs(upd).mean()).astype(np.float32)
        ws[k] = w
    out = tmp_path / f"v{seed}"
    os.makedirs(out)
    st.write(str(out / "model.safetensors"), {k: bf16(v) for k, v in ws.items()})
    return str(out)


def test_runtime_patch_swap_and_rollback(tiny, tmp_path):
    from deltapack.runtime import Runtime
    from deltapack import tlm
    d, _ = tiny
    bp = str(tmp_path / "b.mbp")
    P.pack_base(str(d / "base"), bp)
    deltas = []
    for i, meth in enumerate(("grid4", "sign1")):
        ft = _variant(d, tmp_path, 0.1, i)
        dp, op = str(tmp_path / f"{meth}.mdp"), str(tmp_path / f"{meth}.mbp")
        P.pack_delta(bp, ft, dp, method=meth, base_weights=str(d / "base"))
        P.apply_delta(bp, dp, op)
        deltas.append((dp, op))
    rt = Runtime(bp, str(d / "base"))
    x = [[1, 5, 9, 33, 70, 2]]
    base_logits = rt.logits(x)
    for dp, op in deltas:
        t = rt.activate(dp)
        assert t["pause_ms"] >= 0 and t["tensors"] > 0
        ref = tlm.load(str(d / "base"), op)
        with torch.no_grad():
            assert torch.allclose(rt.logits(x), ref(torch.tensor(x)).logits, atol=1e-5)
    rt.rollback()
    assert torch.equal(rt.logits(x), base_logits)


def test_runtime_multi_adapter_mixed_batch(tiny, tmp_path):
    from deltapack.runtime import Runtime
    from deltapack import tlm
    d, _ = tiny
    bp = str(tmp_path / "b.mbp")
    P.pack_base(str(d / "base"), bp)
    rt = Runtime(bp, str(d / "base"))
    applied = {}
    for i, meth in enumerate(("lowrank", "sign1", "lowrank")):
        ft = _variant(d, tmp_path, 0.2, 10 + i)
        dp, op = str(tmp_path / f"a{i}.mdp"), str(tmp_path / f"a{i}.mbp")
        P.pack_delta(bp, ft, dp, method=meth, base_weights=str(d / "base"))
        P.apply_delta(bp, dp, op)
        rt.load_adapter(f"a{i}", dp)
        applied[f"a{i}"] = op
    x = torch.tensor([[1, 5, 9, 33, 70, 2], [7, 7, 3, 1, 0, 4], [3, 2, 1, 9, 9, 9], [4, 4, 4, 4, 4, 4]])
    route = ["a0", "a1", None, "a2"]
    mixed = rt.logits(x, route)
    for row, name in enumerate(route):
        ref = tlm.load(str(d / "base"), applied[name] if name else bp)
        with torch.no_grad():
            want = ref(x[row:row + 1]).logits[0]
        # adapter adds Δ̂ in fp32; the materialized pack rounds base+Δ̂ to fp16 once
        assert torch.allclose(mixed[row], want, atol=1e-3), (name, (mixed[row] - want).abs().max())
    assert rt.memory_report()["adapters_total_bytes"] > 0


def _child(parent_dir, tmp_path, scale, seed, rank=1):
    """A fine-tune of the model in parent_dir (e.g. abliterated-like edit of instruct)."""
    rng = np.random.default_rng(seed)
    src = st.open_model(str(parent_dir))
    ws = {}
    for k in src:
        w = st.to_f32(src[k].get(k))
        if w.ndim == 2 and "embed" not in k:
            upd = rng.standard_normal((w.shape[0], rank)) @ rng.standard_normal((rank, w.shape[1]))
            w = w + (upd * scale * np.abs(w).mean() / np.abs(upd).mean()).astype(np.float32)
        ws[k] = w
    out = tmp_path / f"c{seed}"
    os.makedirs(out)
    st.write(str(out / "model.safetensors"), {k: bf16(v) for k, v in ws.items()})
    return str(out)


def _chain_packs(d, tmp_path, m1, m2):
    bp = str(tmp_path / "b.mbp")
    P.pack_base(str(d / "base"), bp)
    inst = _variant(d, tmp_path, 0.2, 31)
    abl = _child(inst, tmp_path, 0.1, 32)
    d1, d2 = str(tmp_path / "d1.mdp"), str(tmp_path / "d2.mdp")
    P.pack_delta(bp, inst, d1, method=m1, base_weights=str(d / "base"))
    P.pack_delta(P.open_chain(bp, d1), abl, d2, method=m2, base_weights=inst)
    return bp, d1, d2


def _ref_logits(d, view, x):
    from deltapack import tlm
    m = tlm.build_model(str(d / "base"))
    tlm.set_weights(m, tlm.weights_from_pack(view))
    with torch.no_grad():
        return m(x).logits


X = torch.tensor([[1, 5, 9, 33, 70, 2], [7, 7, 3, 1, 0, 4], [3, 2, 1, 9, 9, 9]])


def test_runtime_adapter_stack(tiny, tmp_path):
    from deltapack.runtime import Runtime
    d, _ = tiny
    bp, d1, d2 = _chain_packs(d, tmp_path, "lowrank", "lowrank")
    rt = Runtime(bp, str(d / "base"))
    with pytest.raises(P.IntegrityError):
        rt.load_adapter("abl", d2)              # its parent (instruct) is not loaded yet
    rt.load_adapter("inst", d1)
    rt.load_adapter("abl", d2)
    assert rt.stack_for("abl") == ("inst", "abl")
    out = rt.logits(X, ["abl", "inst", None])  # one batch: stack, single adapter, base
    want = [_ref_logits(d, P.open_chain(bp, d1, d2), X[0:1])[0],
            _ref_logits(d, P.open_chain(bp, d1), X[1:2])[0],
            _ref_logits(d, P.Pack(bp), X[2:3])[0]]
    for row in range(3):
        assert torch.allclose(out[row], want[row], atol=1e-3), (row, (out[row] - want[row]).abs().max())
    # an explicit stack must sit on the right states, in order
    with pytest.raises(P.IntegrityError):
        rt.logits(X[:1], [["abl"]])
    with pytest.raises(P.IntegrityError):
        rt.logits(X[:1], [["abl", "inst"]])


def test_runtime_patch_chain_push_pop(tiny, tmp_path):
    from deltapack.runtime import Runtime
    d, _ = tiny
    bp, d1, d2 = _chain_packs(d, tmp_path, "grid4", "lowrank")
    rt = Runtime(bp, str(d / "base"))
    base_logits = rt.logits(X)
    t = rt.push(d1)
    assert t["root"] == P.open_chain(bp, d1).root
    assert torch.allclose(rt.logits(X), _ref_logits(d, P.open_chain(bp, d1), X), atol=1e-5)
    rt.push(d2)
    assert torch.allclose(rt.logits(X), _ref_logits(d, P.open_chain(bp, d1, d2), X), atol=1e-5)
    rt.pop()
    assert torch.allclose(rt.logits(X), _ref_logits(d, P.open_chain(bp, d1), X), atol=1e-5)
    rt.activate(d1, d2)                         # whole chain in one pause
    assert torch.allclose(rt.logits(X), _ref_logits(d, P.open_chain(bp, d1, d2), X), atol=1e-5)
    with pytest.raises(P.IntegrityError):
        rt.activate(d2)                         # d2 alone does not fit the base
    rt.rollback()
    assert torch.equal(rt.logits(X), base_logits)


def test_runtime_adapter_on_patched_model(tiny, tmp_path):
    """Heavy step patched in (grid4), light step served as an adapter on top."""
    from deltapack.runtime import Runtime
    d, _ = tiny
    bp, d1, d2 = _chain_packs(d, tmp_path, "grid4", "lowrank")
    rt = Runtime(bp, str(d / "base"))
    with pytest.raises(P.IntegrityError):
        rt.load_adapter("abl", d2)              # model is still the base
    rt.activate(d1)
    rt.load_adapter("abl", d2)
    out = rt.logits(X[:2], ["abl", None])
    assert torch.allclose(out[0], _ref_logits(d, P.open_chain(bp, d1, d2), X[0:1])[0], atol=1e-3)
    assert torch.allclose(out[1], _ref_logits(d, P.open_chain(bp, d1), X[1:2])[0], atol=1e-5)
    rt.rollback()                               # adapter no longer has its parent
    with pytest.raises(P.IntegrityError):
        rt.logits(X[:1], ["abl"])
