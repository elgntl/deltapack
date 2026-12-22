"""Delta strength (views) and merging deltas into one (SPEC §4.6)."""
import json

import numpy as np
import pytest

from deltapack import cli
from deltapack import combine as MG
from deltapack import pack as P
from deltapack import st
from conftest import finetune_of, make_base, save


@pytest.fixture
def three(tmp_path):
    """A base pack and two deltas made for it: a low-rank one (rank-4 changes,
    --method lowrank) and a grid4 one; both also touch layers.0.mlp.up."""
    rng = np.random.default_rng(7)
    B = make_base(rng)
    F1 = finetune_of(B, rng, lr=0.05, vocab_grow=0)
    F2 = finetune_of(B, rng, lr=0.3, vocab_grow=0)
    b, f1, f2 = (save(tmp_path / f"{n}.safetensors", t) for n, t in (("B", B), ("F1", F1), ("F2", F2)))
    base = str(tmp_path / "b.mbp")
    P.pack_base(b, base)
    d1, d2 = str(tmp_path / "d1.mdp"), str(tmp_path / "d2.mdp")
    P.pack_delta(base, f1, d1, method="lowrank", base_weights=b)
    P.pack_delta(base, f2, d2, method="grid4")
    return base, d1, d2


def _f32(view, n):
    return view.tensor_f32(n).astype(np.float32)


def test_strength_scales_the_change(three):
    base, d1, d2 = three
    pb = P.Pack(base)
    for d in (d1, d2):
        a = P.Applied(base, d)
        for alpha in (0.0, 0.5, 2.0):
            v = MG.Scaled(P.Applied(base, d), alpha)
            for n in pb.tensors:
                want = _f32(pb, n) + alpha * (_f32(a, n) - _f32(pb, n))
                got = _f32(v, n)
                tol = 8e-3 * (np.abs(want).max() + 1e-6)          # fp16/bf16 rounding
                assert np.abs(got - want).max() <= tol, (d, alpha, n)
        assert MG.with_strength(a, 1) is a
    # low-rank layers stay layers, scaled exactly
    v = MG.Scaled(P.Applied(base, d1), 0.5)
    n = "layers.0.attn.q.weight"
    assert v.tensors[n]["kind"] == "q4g+lowrank"
    u0 = np.frombuffer(P.Applied(base, d1).layers(n)[-1][1]["U"], "<f2")
    u = np.frombuffer(v.layers(n)[-1][1]["U"], "<f2")
    assert np.array_equal(u, (u0.astype(np.float32) * 0.5).astype(np.float16))
    assert v.root != P.Applied(base, d1).root


def test_merge_adds_changes_by_default(three, tmp_path):
    base, d1, d2 = three
    out = str(tmp_path / "m.mdp")
    r = MG.merge(base, [d1, d2], out)
    m = P.Applied(base, out)
    m.verify()
    pb, a1, a2 = P.Pack(base), P.Applied(base, d1), P.Applied(base, d2)
    for n in pb.tensors:
        want = _f32(a1, n) + _f32(a2, n) - _f32(pb, n)
        e = _f32(m, n) - want
        if n in ("embed.weight", "layers.0.norm.weight"):
            assert np.abs(e).max() == 0, n             # unchanged
        elif n == "odd.weight":                        # raw bf16
            assert np.abs(e).max() <= 8e-3 * np.abs(want).max(), n
        else:                                          # coded on the base grid
            step = np.abs(_f32(pb, n)).max() / 7
            assert np.sqrt(np.mean(e * e)) <= 0.35 * step and np.abs(e).max() <= 2.5 * step, n
    assert json.loads(r["meta"]["merged_from"])[1]["strength"] == 1.0


def test_merge_of_low_rank_deltas_is_exact(three, tmp_path):
    base, d1, _ = three
    out = str(tmp_path / "m.mdp")
    MG.merge(base, [d1, d1], out, strengths=[1.0, 0.5])
    tm = json.loads(st.SafeFile(out).metadata["tensors"])
    n = "layers.0.attn.q.weight"
    r1 = json.loads(st.SafeFile(d1).metadata["tensors"])[n]["delta_meta"]["rank"]
    assert tm[n]["kind"] == "lowrank" and tm[n]["delta_meta"]["rank"] == 2 * r1
    a1, m = P.Applied(base, d1), P.Applied(base, out)
    np.testing.assert_allclose(m.delta_f32(n), 1.5 * a1.delta_f32(n), rtol=0, atol=2e-3 * np.abs(a1.delta_f32(n)).max())


def test_merge_refuses_what_it_cannot_do(three, tmp_path):
    base, d1, d2 = three
    with pytest.raises(ValueError, match="two or more"):
        MG.merge(base, [d1], str(tmp_path / "x.mdp"))
    half = str(tmp_path / "half.mdp")                  # one delta at a strength: fine
    MG.merge(base, [d1], half, strengths=[0.5])
    n = "layers.0.attn.q.weight"
    np.testing.assert_allclose(P.Applied(base, half).delta_f32(n),
                               0.5 * P.Applied(base, d1).delta_f32(n), atol=1e-3)
    with pytest.raises(ValueError, match="strengths for"):
        MG.merge(base, [d1, d2], str(tmp_path / "x.mdp"), strengths=[1.0])


def test_merge_refuses_scaling_a_grown_vocab(tmp_path):
    rng = np.random.default_rng(8)
    B = make_base(rng)
    b = save(tmp_path / "B.safetensors", B)
    f1 = save(tmp_path / "F1.safetensors", finetune_of(B, rng, lr=0.05, vocab_grow=4))
    f2 = save(tmp_path / "F2.safetensors", finetune_of(B, rng, lr=0.05, vocab_grow=0))
    base = str(tmp_path / "b.mbp")
    P.pack_base(b, base)
    d1, d2 = str(tmp_path / "d1.mdp"), str(tmp_path / "d2.mdp")
    P.pack_delta(base, f1, d1)
    P.pack_delta(base, f2, d2)
    MG.merge(base, [d1, d2], str(tmp_path / "ok.mdp"))            # strength 1: taken as is
    with pytest.raises(ValueError, match="resized tensor"):
        MG.merge(base, [d1, d2], str(tmp_path / "x.mdp"), strengths=[0.5, 1.0])


def test_cli_merge_and_strength(three, tmp_path, capsys):
    base, d1, d2 = three
    out = str(tmp_path / "m.mdp")
    assert cli.main(["merge", base, d1, d2, "-o", out, "-q"]) == 0
    assert cli.main(["merge", base, d1, d2, "-o", str(tmp_path / "h.mdp"), "--strength", "1,0.5",
                     "-q"]) == 0
    assert cli.main(["get", base, out, "-o", str(tmp_path / "folder"), "--strength", "0.5",
                     "-q"]) == 0
    assert cli.main(["get", base, out, "-o", str(tmp_path / "x.mbp"), "--strength", "0.5"]) != 0
    assert "can't hold a strength" in capsys.readouterr().err
