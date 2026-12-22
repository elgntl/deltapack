import json
import os

import numpy as np
import pytest

from modeldelta import methods as M
from modeldelta import pack as P
from modeldelta import st
from modeldelta.cli import main
from modeldelta.measure import measure
from modeldelta.pick import pick_base

from conftest import finetune_of, make_base, save


def _lowrank_update(rng, m=256, n=192, r=3, scale=0.01):
    return (rng.standard_normal((m, r)) @ rng.standard_normal((r, n))).astype(np.float32) * scale


def test_lowrank_recovers_exact_low_rank_update():
    d = _lowrank_update(np.random.default_rng(0))
    kind, s, meta = M.encode("lowrank", d, M.Options(energy=0.999))
    assert kind == "lowrank" and meta["rank"] == 3
    assert M.fidelity(d, M.decode(kind, s, d.shape, meta))["cosine"] > 0.9999


def test_lowrank_respects_max_rank():
    d = np.random.default_rng(1).standard_normal((128, 128)).astype(np.float32)
    _, _, meta = M.encode("lowrank", d, M.Options(energy=0.99, max_rank=8))
    assert meta["rank"] == 8


@pytest.mark.parametrize("outliers", [0.0, 0.01, 0.05])
def test_sign1_fidelity_and_size(outliers):
    d = np.random.default_rng(2).standard_normal((256, 512)).astype(np.float32)
    kind, s, meta = M.encode("sign1", d, M.Options(outliers=outliers))
    d_hat = M.decode(kind, s, d.shape, meta)
    cos = M.fidelity(d, d_hat)["cosine"]
    assert cos > 0.79  # sqrt(2/pi) ≈ 0.798 for Gaussian with pure sign
    bits = 8 * sum(len(v) for v in s.values()) / d.size
    assert bits < 1.05 + 40 * outliers, bits
    if outliers:
        idx = np.argsort(-np.abs(d).ravel())[: meta["outliers"]]
        assert np.allclose(d_hat.ravel()[idx], d.ravel()[idx], rtol=1e-3)


def test_sign1_outliers_improve_fidelity():
    d = np.random.default_rng(3).standard_t(3, (256, 512)).astype(np.float32)  # heavy tails
    cos = []
    for o in (0.0, 0.01):
        kind, s, meta = M.encode("sign1", d, M.Options(outliers=o))
        cos.append(M.fidelity(d, M.decode(kind, s, d.shape, meta))["cosine"])
    assert cos[1] > cos[0] + 0.02, cos


def test_sign1_rejects_corrupt_outlier_index():
    d = np.random.default_rng(4).standard_normal((64, 64)).astype(np.float32)
    kind, s, meta = M.encode("sign1", d, M.Options(outliers=0.02))
    from modeldelta import quant as Q
    gaps = np.frombuffer(Q.unz(s["oidx"], 1 << 20), "<u4").copy()
    gaps[-1] = 10_000_000
    s["oidx"] = Q.z(gaps.tobytes())
    with pytest.raises(ValueError):
        M.decode(kind, s, d.shape, meta)


def test_auto_picks_lowrank_unless_far_larger_than_sign1():
    rng = np.random.default_rng(5)
    assert M.encode("auto", _lowrank_update(rng), M.Options())[0] == "lowrank"
    # dense 2048x2048: lowrank-64 is 0.5 MB vs sign1 0.6 MB -> lowrank
    assert M.encode("auto", rng.standard_normal((2048, 2048)).astype(np.float32),
                    M.Options())[0] == "lowrank"
    # skinny 16x4096 dense: lowrank-64 would be 8x+ bigger than sign1 -> sign1
    assert M.encode("auto", rng.standard_normal((16, 4096)).astype(np.float32),
                    M.Options())[0] == "sign1"


def _models(tmp_path):
    rng = np.random.default_rng(7)
    base = make_base(rng)
    ft = finetune_of(base, rng, lr=0.05, vocab_grow=0)
    ft["layers.0.mlp.up.weight"] = ft["layers.0.mlp.up.weight"] + \
        rng.standard_normal((256, 128)).astype(np.float32) * 0.01  # dense part
    return (save(tmp_path / "base.st", base), save(tmp_path / "ft.st", ft))


@pytest.mark.parametrize("method", ["lowrank", "sign1", "auto"])
def test_unmerged_methods_end_to_end(tmp_path, method):
    base_st, ft_st = _models(tmp_path)
    bp, dp, op = (str(tmp_path / n) for n in ("b.mbp", "d.mdp", "o.mbp"))
    P.pack_base(base_st, bp)
    meta = P.pack_delta(bp, ft_st, dp, method=method, base_weights=base_st)
    P.apply_delta(bp, dp, op)
    out = P.Pack(op)
    out.verify()
    kinds = {m["kind"] for m in out.tensors.values()}
    assert any(k.startswith("q4g+") for k in kinds)
    # unchanged tensors are shipped as "same", not re-encoded
    assert '"same"' in meta["kinds"] or "same" in meta["kinds"]
    # materialized output ≈ deq(base) + true update
    B, F = st.SafeFile(base_st), st.SafeFile(ft_st)
    name = "layers.0.attn.q.weight"
    d_true = st.to_f32(F.get(name)) - st.to_f32(B.get(name))
    assert M.fidelity(d_true, out.delta_f32(name))["cosine"] > 0.79
    # deterministic: apply twice, identical bytes
    P.apply_delta(bp, dp, op + "2")
    assert open(op, "rb").read() == open(op + "2", "rb").read()


def test_unmerged_tamper_detected(tmp_path):
    base_st, ft_st = _models(tmp_path)
    bp, dp, op = (str(tmp_path / n) for n in ("b.mbp", "d.mdp", "o.mbp"))
    P.pack_base(base_st, bp)
    P.pack_delta(bp, ft_st, dp, method="sign1", base_weights=base_st)
    P.apply_delta(bp, dp, op)
    raw = bytearray(open(op, "rb").read())
    raw[-7] ^= 0x10
    open(op, "wb").write(bytes(raw))
    with pytest.raises((P.IntegrityError, ValueError)):
        P.Pack(op).verify()


def test_unmerged_methods_need_base_weights(tmp_path):
    base_st, ft_st = _models(tmp_path)
    P.pack_base(base_st, str(tmp_path / "b.mbp"))
    with pytest.raises(ValueError, match="base weights"):
        P.pack_delta(str(tmp_path / "b.mbp"), ft_st, str(tmp_path / "d.mdp"), method="sign1")


def test_measure_compares_methods(tmp_path):
    base_st, ft_st = _models(tmp_path)
    s = measure(base_st, ft_st, methods=("lowrank", "sign1", "auto"), log=lambda *a: None)["summary"]
    bm = s["by_method"]
    assert set(bm) == {"grid4", "lowrank", "sign1", "auto"}
    assert bm["lowrank"]["update_cosine"] > bm["grid4"]["update_cosine"]
    assert bm["auto"]["update_cosine"] > 0.8


def test_pick_base_prefers_the_center(tmp_path):
    rng = np.random.default_rng(11)
    root = {f"w{i}": rng.standard_normal((128, 128)).astype(np.float32) * 0.05 for i in range(3)}
    hub = finetune_of(root, rng, lr=0.5, rank=128, vocab_grow=0)  # heavy, dense: "instruct"
    kids = [finetune_of(hub, rng, lr=0.05, rank=2, vocab_grow=0) for _ in range(3)]  # LoRA-like
    paths = [save(tmp_path / "root.st", root), save(tmp_path / "hub.st", hub)] + \
        [save(tmp_path / f"kid{i}.st", k) for i, k in enumerate(kids)]
    rep = pick_base(paths, sample=1.0, log=None)
    assert rep["recommended_base"] == paths[1]


def test_cli_methods_and_picker(tmp_path, capsys):
    base_st, ft_st = _models(tmp_path)
    bp, dp, op = (str(tmp_path / n) for n in ("b.mbp", "d.mdp", "o.mbp"))
    assert main(["pack-base", base_st, bp]) == 0
    assert main(["pack", bp, ft_st, dp, "--method", "auto", "--base-weights", base_st,
                 "--energy", "0.95", "--outliers", "0"]) == 0
    assert main(["apply", bp, dp, op]) == 0
    assert main(["export", op, str(tmp_path / "o.safetensors")]) == 0
    assert main(["measure", base_st, ft_st, "--methods", "lowrank,sign1"]) == 0
    assert main(["measure", base_st, ft_st, "--methods", "nope"]) == 1
    assert main(["pick-base", base_st, ft_st, "--sample", "0.5"]) == 0
    assert "recommended base" in capsys.readouterr().out


def test_auto_prefers_faithful_lowrank_on_small_tensors():
    # k_proj-like 128x896 rank-16 update: sign1 is a bit smaller, lowrank is exact
    rng = np.random.default_rng(12)
    d = _lowrank_update(rng, m=128, n=896, r=16)
    assert M.encode("auto", d, M.Options())[0] == "lowrank"


def test_auto_measured_choice_prefers_more_accurate():
    rng = np.random.default_rng(13)
    # rank-40 update: energy target unreachable at max_rank 32 -> lowrank at max rank
    d = _lowrank_update(rng, m=512, n=512, r=40) + 0.001 * rng.standard_normal((512, 512)).astype(np.float32)
    kind, _, meta = M.encode("auto", d, M.Options(max_rank=32))
    assert kind == "lowrank" and meta["rank"] == 32


def test_pick_cost_when_energy_target_unreachable():
    from modeldelta.pick import pair_cost
    d = np.random.default_rng(14).standard_normal((256, 256)).astype(np.float32)
    b, cos, kind = pair_cost(d, d.shape, M.Options(max_rank=16))
    assert kind == "lowrank" and b == 2 * 16 * 512 and 0 < cos < 1


def test_auto_sends_capped_tensors_to_grid4(tmp_path):
    """v1.3: where the energy target is unreachable within max_rank, auto codes grid4."""
    rng = np.random.default_rng(21)
    base = {"low.weight": rng.standard_normal((128, 256)).astype(np.float32) * 0.05,
            "full.weight": rng.standard_normal((128, 256)).astype(np.float32) * 0.05}
    u = _lowrank_update(rng, m=128, n=256, r=2)
    u *= 0.2 * 0.05 / np.sqrt(np.mean(u ** 2))  # 20% of the weights' rms, well above bf16 noise
    ft = {"low.weight": base["low.weight"] + u,
          "full.weight": base["full.weight"] + 0.02 * rng.standard_normal((128, 256)).astype(np.float32)}
    bp, fp = save(tmp_path / "b.safetensors", base), save(tmp_path / "f.safetensors", ft)
    P.pack_base(bp, str(tmp_path / "b.mbp"))
    meta = P.pack_delta(str(tmp_path / "b.mbp"), fp, str(tmp_path / "d.mdp"), method="auto",
                        base_weights=bp, opt=M.Options(max_rank=16))
    t = json.loads(meta["tensors"])
    assert t["low.weight"]["kind"] == "lowrank" and t["full.weight"]["kind"] == "grid4"
    P.apply_delta(str(tmp_path / "b.mbp"), str(tmp_path / "d.mdp"), str(tmp_path / "f.mbp"))
    P.Pack(str(tmp_path / "f.mbp")).verify()
