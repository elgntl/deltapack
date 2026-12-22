"""Conv kernels (image models): coded through the matrix view [out, in*kh*kw]."""
import numpy as np
import pytest

from modeldelta import measure, methods as M, pack as P, quant as Q, st
from modeldelta.export import export_lora

from conftest import save


def _models(rng):
    base = {
        "conv.weight": rng.standard_normal((32, 64, 3, 3)).astype(np.float32) * 0.05,  # 576 = 9*64
        "proj.weight": rng.standard_normal((32, 64, 1, 1)).astype(np.float32) * 0.05,
        "conv_in.weight": rng.standard_normal((32, 4, 3, 3)).astype(np.float32),        # 36: raw
        "lin.weight": rng.standard_normal((64, 128)).astype(np.float32) * 0.05,
    }
    ft = {}
    for k, w in base.items():
        a = rng.standard_normal((w.shape[0], 2)).astype(np.float32)
        b = rng.standard_normal((2, Q.mat(w.shape)[1])).astype(np.float32)
        u = (a @ b).reshape(w.shape)
        ft[k] = w + 0.2 * u * np.sqrt(np.mean(w ** 2) / np.mean(u ** 2))
    return base, ft


def test_matrix_view_eligibility():
    assert Q.mat((32, 64, 3, 3)) == (32, 576)
    assert Q.eligible((32, 64, 3, 3), "F16", 64)
    assert not Q.eligible((32, 4, 3, 3), "F16", 64)
    assert not Q.eligible((64,), "F16", 64)


@pytest.mark.parametrize("method", ["grid4", "lowrank", "sign1", "auto"])
def test_conv_roundtrip(tmp_path, method):
    rng = np.random.default_rng(3)
    base, ft = _models(rng)
    bp, fp = save(tmp_path / "b.safetensors", base), save(tmp_path / "f.safetensors", ft)
    P.pack_base(bp, str(tmp_path / "b.mbp"))
    b = P.Pack(str(tmp_path / "b.mbp"))
    assert b.tensors["conv.weight"]["kind"] == "q4g"
    assert b.tensors["conv_in.weight"]["kind"] == "raw"
    assert b.tensor_f16("conv.weight").shape == (32, 64, 3, 3)
    b.verify()
    P.pack_delta(str(tmp_path / "b.mbp"), fp, str(tmp_path / "d.mdp"), method=method,
                 base_weights=bp)
    P.apply_delta(str(tmp_path / "b.mbp"), str(tmp_path / "d.mdp"), str(tmp_path / "f.mbp"))
    out = P.Pack(str(tmp_path / "f.mbp"))
    out.verify()
    for k in ("conv.weight", "proj.weight"):
        w = out.tensor_f16(k).astype(np.float32)
        assert w.shape == ft[k].shape
        upd_true = ft[k] - base[k]
        upd_got = w - b.tensor_f16(k).astype(np.float32)
        cos = float((upd_true * upd_got).sum() / np.linalg.norm(upd_true) / np.linalg.norm(upd_got))
        assert cos > {"grid4": 0.3, "sign1": 0.75}.get(method, 0.9), (k, cos)


def test_conv_lora_export_shapes(tmp_path):
    rng = np.random.default_rng(4)
    base, ft = _models(rng)
    bp, fp = save(tmp_path / "b.safetensors", base), save(tmp_path / "f.safetensors", ft)
    P.pack_base(bp, str(tmp_path / "b.mbp"))
    P.pack_delta(str(tmp_path / "b.mbp"), fp, str(tmp_path / "d.mdp"), method="lowrank",
                 base_weights=bp)
    export_lora(str(tmp_path / "d.mdp"), str(tmp_path / "lora"), allow_partial=True)
    t = st.open_model(str(tmp_path / "lora" / "adapter_model.safetensors"))
    a = t["base_model.model.conv.lora_A.weight"].get("base_model.model.conv.lora_A.weight")
    bb = t["base_model.model.conv.lora_B.weight"].get("base_model.model.conv.lora_B.weight")
    assert a.shape[1:] == (64, 3, 3) and bb.shape[0] == 32 and bb.shape[2:] == (1, 1)
    # the exported pair reproduces the coded delta
    r = a.shape[0]
    d = (st.to_f32(bb).reshape(32, r) @ st.to_f32(a).reshape(r, -1))
    meta = __import__("json").loads(st.SafeFile(str(tmp_path / "d.mdp")).metadata["tensors"])
    f = st.SafeFile(str(tmp_path / "d.mdp"))
    streams = {k: f.get_bytes(f"conv.weight::d::{k}") for k in meta["conv.weight"]["streams"]}
    ref = M.decode("lowrank", streams, Q.mat(meta["conv.weight"]["shape"]),
                   meta["conv.weight"]["delta_meta"])
    assert np.allclose(d, ref, atol=1e-3)


def test_measure_handles_conv(tmp_path):
    rng = np.random.default_rng(5)
    base, ft = _models(rng)
    bp, fp = save(tmp_path / "b.safetensors", base), save(tmp_path / "f.safetensors", ft)
    res = measure.measure(bp, fp, log=lambda *a: None, methods=("lowrank",))
    res = res["summary"]
    assert res["tensors_compared"] == 4
    assert res["by_method"]["lowrank"]["update_cosine"] > 0.9
