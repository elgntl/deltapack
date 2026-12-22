"""q8g: the 8-bit output layer (SPEC §3.1, v1.7) and grid8 deltas on it."""
import json
import os

import numpy as np
import pytest

from deltapack import pack as P
from deltapack import quant as Q
from deltapack import st
from conftest import bf16


def test_q8g_error_bound_and_grid8_round_trip():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((32, 256)).astype(np.float32)
    q, s = Q.quantize8(w)
    assert q.min() >= -127 and q.max() <= 127
    step = np.repeat(s.astype(np.float32), 32, axis=1)
    err = np.abs(Q.dequant(q, s, 32).astype(np.float32) - w)
    assert (err <= 0.5 * step + 1e-3 * np.abs(w) + 1e-6).all()
    assert np.array_equal(Q.quantize8(w)[0], q)                      # deterministic
    # a small change: coded on the base grid, no escapes, nearly free
    f = w + 0.001 * rng.standard_normal(w.shape).astype(np.float32)
    streams = Q.grid8_encode(q, s, f)
    q2, s2 = Q.grid8_apply(q, s, streams)
    assert np.array_equal(s2, s)
    assert np.abs(q2.astype(int) - np.clip(np.rint(f.reshape(32, 8, 32) / s.astype(np.float32)[..., None]),
                                           -127, 127).reshape(32, 256)).max() == 0
    # a group whose range grows past ±127 escapes with its own scale
    f[5, :32] *= 3
    q3, s3 = Q.grid8_apply(q, s, Q.grid8_encode(q, s, f))
    assert s3[5, 0] != s[5, 0]
    d = Q.dequant(q3, s3, 32).astype(np.float32)
    assert np.abs(d[5, :32] - f[5, :32]).max() <= 0.5 * float(s3[5, 0]) * 1.01


def test_grid8_rejects_out_of_range():
    q, s = Q.quantize8(np.ones((1, 32), np.float32))
    bad = {"diff": Q.z(np.full(32, 5, "<i2").tobytes()), "esc_idx": Q.z(b""),
           "esc_scale": Q.z(b""), "esc_codes": Q.z(b"")}
    with pytest.raises(ValueError):
        Q.grid8_apply(q, s, bad)


def _model(d, ws, tie):
    os.makedirs(d, exist_ok=True)
    st.write(os.path.join(d, "model.safetensors"), {k: bf16(v) for k, v in ws.items()})
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"architectures": ["Qwen2ForCausalLM"], "tie_word_embeddings": tie}, f)
    return d


@pytest.mark.parametrize("tie", [True, False])
def test_output_layer_is_8_bit_and_deltas_keep_it(tmp_path, tie):
    rng = np.random.default_rng(1)
    B = {"model.embed_tokens.weight": rng.standard_normal((96, 64)).astype(np.float32) * 0.02,
         "model.layers.0.mlp.up_proj.weight": rng.standard_normal((128, 64)).astype(np.float32) * 0.05,
         "model.norm.weight": np.ones(64, np.float32)}
    if not tie:
        B["lm_head.weight"] = rng.standard_normal((96, 64)).astype(np.float32) * 0.02
    out = "model.embed_tokens.weight" if tie else "lm_head.weight"
    base = str(tmp_path / "b.mbp")
    P.pack_base(_model(str(tmp_path / "B"), B, tie), base)
    p = P.Pack(base)
    kinds = {n: e["kind"] for n, e in p.tensors.items()}
    assert kinds[out] == "q8g" and kinds["model.layers.0.mlp.up_proj.weight"] == "q4g"
    if not tie:
        assert kinds["model.embed_tokens.weight"] == "q4g"        # input side stays 4-bit
    w = st.to_f32(st.open_model(str(tmp_path / "B"))[out].get(out))
    assert np.abs(p.tensor_f32(out) - w).max() < np.abs(w).max() / 127
    p.verify()

    # fine-tune: output layer changed slightly, then grown (new tokens)
    F1 = {k: v.copy() for k, v in B.items()}
    F1[out] = F1[out] + 0.002 * rng.standard_normal(F1[out].shape).astype(np.float32)
    F2 = dict(F1)
    F2[out] = np.concatenate([F1[out], rng.standard_normal((8, 64)).astype(np.float32) * 0.02])
    if tie:
        F2["model.embed_tokens.weight"] = F2[out]
    for name, F, want in (("F1", F1, "grid8"), ("F2", F2, "q8g")):
        dpath = str(tmp_path / f"{name}.mdp")
        P.pack_delta(base, _model(str(tmp_path / name), F, tie), dpath)
        dm = json.loads(st.SafeFile(dpath).metadata["tensors"])
        assert dm[out]["kind"] == want
        v = P.Applied(base, dpath)
        v.verify()
        assert v.tensors[out]["kind"] == "q8g"
        ref = st.to_f32(st.open_model(str(tmp_path / name))[out].get(out))
        assert np.abs(v.tensor_f32(out) - ref).max() < np.abs(ref).max() / 100
        baked = str(tmp_path / f"{name}.mbp")
        P.write_view(v, baked)                                       # bake: stays 8-bit
        bp = P.Pack(baked)
        bp.verify()
        assert bp.tensors[out]["kind"] == "q8g" and bp.root == v.root


def test_output_bits_4_keeps_everything_4_bit(tmp_path):
    rng = np.random.default_rng(2)
    B = {"model.embed_tokens.weight": rng.standard_normal((96, 64)).astype(np.float32)}
    base = str(tmp_path / "b.mbp")
    P.pack_base(_model(str(tmp_path / "B"), B, True), base, output_bits=4)
    assert P.Pack(base).tensors["model.embed_tokens.weight"]["kind"] == "q4g"


def test_no_8_bit_layer_outside_causal_lms(tmp_path):
    rng = np.random.default_rng(3)
    d = str(tmp_path / "unet")
    os.makedirs(d)
    st.write(os.path.join(d, "model.safetensors"),
             {"conv.weight": bf16(rng.standard_normal((64, 64)).astype(np.float32))})
    P.pack_base(d, str(tmp_path / "u.mbp"))
    assert not P.uses_q8(P.Pack(str(tmp_path / "u.mbp")))
