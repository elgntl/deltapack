"""Calibrated encoders must lower *output* error ‖ΔX‖ versus their plain versions."""
import numpy as np

from modeldelta import calib as C
from modeldelta import methods as M
from modeldelta import pack as P
from modeldelta import quant as Q

from conftest import finetune_of, make_base, save

G = 64


def _H(n, rng, outlier_cols=8):
    # correlated activations with a few large channels, like real LLM inputs
    X = rng.standard_normal((4096, n)).astype(np.float32) @ \
        (np.eye(n) + 0.3 * rng.standard_normal((n, n)) / np.sqrt(n)).astype(np.float32)
    X[:, :outlier_cols] *= 20
    return (X.T @ X / X.shape[0]).astype(np.float32)


def test_gptq_lowers_output_error_on_fixed_grid():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((64, 256)).astype(np.float32)
    H = _H(256, rng)
    q, s = Q.quantize(w, G)
    qg = C.gptq_codes(w, s, H, G)
    assert qg.min() >= -8 and qg.max() <= 7
    e_rtn = C.output_error(w, Q.dequant(q, s, G).astype(np.float32), H)
    e_gptq = C.output_error(w, Q.dequant(qg, s, G).astype(np.float32), H)
    assert e_gptq < 0.9 * e_rtn, (e_gptq, e_rtn)


def test_calibrated_sign1_lowers_output_error():
    rng = np.random.default_rng(1)
    d = rng.standard_normal((128, 256)).astype(np.float32)
    H = _H(256, rng)
    opt = M.Options(outliers=0.01)
    errs = []
    for h in (None, H):
        kind, s, meta = M.encode("sign1", d, opt, H=h)
        errs.append(C.output_error(d, M.decode(kind, s, d.shape, meta), H))
    assert errs[1] < 0.9 * errs[0], errs


def test_whitened_lowrank_lowers_output_error_at_same_rank():
    rng = np.random.default_rng(2)
    d = rng.standard_normal((128, 256)).astype(np.float32)  # full rank: truncation matters
    H = _H(256, rng)
    opt = M.Options(energy=1.1, max_rank=16)  # unreachable target -> rank 16 both ways
    errs = []
    for h in (None, H):
        kind, s, meta = M.encode("lowrank", d, opt, H=h)
        assert meta["rank"] == 16
        errs.append(C.output_error(d, M.decode(kind, s, d.shape, meta), H))
    assert errs[1] < 0.95 * errs[0], errs


def test_absorb_fits_base_quant_error_too():
    rng = np.random.default_rng(3)
    b = rng.standard_normal((128, 256)).astype(np.float32) * 0.05
    upd = (rng.standard_normal((128, 4)) @ rng.standard_normal((4, 256))).astype(np.float32) * 0.002
    f = b + upd
    q, s = Q.quantize(b, G)
    deq = Q.dequant(q, s, G).astype(np.float32)
    errs = []
    for absorb in (False, True):
        opt = M.Options(energy=0.999, absorb=absorb)
        kind, st_, meta = M.encode("lowrank", upd, opt, d_fit=f - deq)
        errs.append(float(np.linalg.norm(f - (deq + M.decode(kind, st_, f.shape, meta)))))
    assert errs[1] < errs[0], errs


def test_calibrated_packs_roundtrip(tmp_path):
    rng = np.random.default_rng(4)
    base = make_base(rng)
    ft = finetune_of(base, rng, lr=0.1, vocab_grow=0)
    b, f = save(tmp_path / "b.st", base), save(tmp_path / "f.st", ft)
    hess = {k: _H(v.shape[1], rng) for k, v in base.items()
            if v.ndim == 2 and v.shape[1] % G == 0 and k != "embed.weight"}
    bp = str(tmp_path / "b.mbp")
    meta = P.pack_base(b, bp, hess=hess)
    assert "calibration" in meta
    P.Pack(bp).verify()
    for method in ("grid4", "sign1", "lowrank", "auto"):
        dp, op = str(tmp_path / f"{method}.mdp"), str(tmp_path / f"{method}.mbp")
        P.pack_delta(bp, f, dp, method=method, base_weights=None if method == "grid4" else b,
                     hess=hess, opt=M.Options(absorb=True))
        P.apply_delta(bp, dp, op)
        P.Pack(op).verify()
