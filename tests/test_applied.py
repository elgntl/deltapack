"""Lazy apply (pack.Applied) equals apply_delta's output, tensor by tensor."""
import numpy as np
import pytest

from modeldelta import pack as P


@pytest.mark.parametrize("method", ["grid4", "lowrank", "sign1", "auto"])
def test_applied_matches_apply(tmp_path, pair, method):
    bp, fp, _, _ = pair
    P.pack_base(bp, str(tmp_path / "b.mbp"))
    P.pack_delta(str(tmp_path / "b.mbp"), fp, str(tmp_path / "d.mdp"), method=method,
                 base_weights=bp)
    P.apply_delta(str(tmp_path / "b.mbp"), str(tmp_path / "d.mdp"), str(tmp_path / "f.mbp"))
    full = P.Pack(str(tmp_path / "f.mbp"))
    lazy = P.Applied(str(tmp_path / "b.mbp"), str(tmp_path / "d.mdp"))
    lazy.verify()
    assert set(lazy.tensors) == set(full.tensors)
    for n in full.tensors:
        assert np.array_equal(lazy.tensor_f16(n), full.tensor_f16(n)), n


def test_applied_detects_wrong_base(tmp_path, pair):
    bp, fp, _, _ = pair
    P.pack_base(bp, str(tmp_path / "b.mbp"))
    P.pack_base(fp, str(tmp_path / "other.mbp"))
    P.pack_delta(str(tmp_path / "b.mbp"), fp, str(tmp_path / "d.mdp"))
    with pytest.raises(P.IntegrityError):
        P.Applied(str(tmp_path / "other.mbp"), str(tmp_path / "d.mdp"))


def test_tensor_f32_handles_raw_bf16(tmp_path, pair):
    bp, fp, base, ft = pair
    P.pack_base(bp, str(tmp_path / "b.mbp"))
    P.pack_delta(str(tmp_path / "b.mbp"), fp, str(tmp_path / "d.mdp"))
    lazy = P.Applied(str(tmp_path / "b.mbp"), str(tmp_path / "d.mdp"))
    b = P.Pack(str(tmp_path / "b.mbp"))
    for name in ("layers.0.norm.weight", "odd.weight"):  # raw bf16: unchanged, and changed
        assert lazy.tensors[name]["kind"] in ("same", "raw")
        assert np.allclose(lazy.tensor_f32(name), ft[name], atol=1e-2)
        assert np.allclose(b.tensor_f32(name), base[name], atol=1e-2)
