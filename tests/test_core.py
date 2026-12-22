import json
import os
import struct

import numpy as np
import pytest

from deltapack import pack as P
from deltapack import quant as Q
from deltapack import st
from deltapack.cli import main
from deltapack.measure import measure

from conftest import bf16, finetune_of, make_base, save

G = 64


def test_safetensors_bf16_roundtrip(tmp_path):
    x = np.array([[1.0, -2.5, 3.140625, 0.0]], np.float32)
    st.write(str(tmp_path / "a.st"), {"x": bf16(x), "y": np.arange(5, dtype=np.int32)})
    f = st.SafeFile(str(tmp_path / "a.st"))
    assert np.array_equal(st.to_f32(f.get("x")), x)
    assert f.get("y").array.tolist() == [0, 1, 2, 3, 4]


def test_safetensors_rejects_bad_offsets(tmp_path):
    hdr = json.dumps({"x": {"dtype": "F32", "shape": [4], "data_offsets": [0, 999]}}).encode()
    p = tmp_path / "bad.st"
    p.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 16)
    with pytest.raises(st.FormatError):
        st.SafeFile(str(p))


def test_q4g_error_bound_and_determinism():
    rng = np.random.default_rng(1)
    w = rng.standard_normal((32, 128)).astype(np.float32)
    errs = {}
    for rule, bound in (("amax7", 0.5), ("search", 2.0)):   # search may clip: |w|/|s| <= 9 vs codes -8..7
        q, s = Q.quantize(w, G, rule)
        assert q.min() >= -8 and q.max() <= 7
        deq = Q.dequant(q, s, G).astype(np.float32)
        step = np.abs(np.repeat(s.astype(np.float32), G, axis=1))
        assert np.all(np.abs(w - deq) <= step * bound + np.abs(w) * 2e-3 + 1e-6), rule
        q2, s2 = Q.quantize(w.copy(), G, rule)
        assert Q.digest_q4g(w.shape, q, s, G) == Q.digest_q4g(w.shape, q2, s2, G)
        errs[rule] = np.square(Q._groups(w - deq, G)).sum(axis=2)
    # per group, the search never does worse than amax/7 (d = 7 is one of its candidates)
    assert np.all(errs["search"] <= errs["amax7"] * (1 + 1e-3) + 1e-9)
    assert errs["search"].sum() < 0.8 * errs["amax7"].sum()


def test_nibble_roundtrip_odd_length():
    q = np.array([-8, 7, 0, -1, 3], np.int8)
    assert np.array_equal(Q.unpack_nibbles(Q.pack_nibbles(q), (5,)), q)


def test_grid_delta_matches_direct_shared_grid_quantization():
    rng = np.random.default_rng(2)
    b = rng.standard_normal((64, 128)).astype(np.float32)
    f = b + 0.05 * rng.standard_normal(b.shape).astype(np.float32)
    qB, sB = Q.quantize(b, G)
    q, s = Q.grid_apply(qB, sB, Q.grid_encode(qB, sB, f, G), G)
    direct = np.clip(Q.codes_raw(f, sB, G), -8, 7).astype(np.int8).reshape(f.shape)
    assert np.array_equal(s, sB)  # small update: no escapes
    assert np.array_equal(q, direct)


def test_grid_delta_escapes_when_range_grows():
    rng = np.random.default_rng(3)
    b = rng.standard_normal((8, 128)).astype(np.float32)
    f = b.copy()
    f[0, :64] *= 3.0  # first group leaves the base grid's range
    qB, sB = Q.quantize(b, G)
    q, s = Q.grid_apply(qB, sB, Q.grid_encode(qB, sB, f, G), G)
    assert s[0, 0] != sB[0, 0]
    assert np.array_equal(s[1:], sB[1:])
    qf, sf = Q.quantize(f[:1, :64], G)
    assert np.array_equal(q[0, :64], qf[0]) and s[0, 0] == sf[0, 0]


def test_identical_finetune_gives_tiny_delta(tmp_path, pair):
    base_st, _, base, _ = pair
    P.pack_base(base_st, str(tmp_path / "b.mbp"))
    P.pack_delta(str(tmp_path / "b.mbp"), base_st, str(tmp_path / "same.mdp"))
    assert os.path.getsize(tmp_path / "same.mdp") < 0.1 * os.path.getsize(tmp_path / "b.mbp")
    m = P.apply_delta(str(tmp_path / "b.mbp"), str(tmp_path / "same.mdp"), str(tmp_path / "o.mbp"))
    assert m["root_sha256"] == P.Pack(str(tmp_path / "b.mbp")).root


def test_end_to_end_pack_apply_verify(tmp_path, pair):
    base_st, ft_st, base, ft = pair
    bp, dp, op = (str(tmp_path / n) for n in ("b.mbp", "d.mdp", "o.mbp"))
    P.pack_base(base_st, bp)
    P.Pack(bp).verify()
    P.pack_delta(bp, ft_st, dp, target_id="ft")
    P.apply_delta(bp, dp, op)
    out = P.Pack(op)
    out.verify()
    # applied pack == fine-tune quantized on the base grid (deterministic decode)
    for name in ("layers.0.attn.q.weight", "layers.0.mlp.down.weight"):
        f32 = st.to_f32(st.SafeFile(ft_st).get(name))
        approx = out.tensor_f16(name).astype(np.float32)
        assert np.sqrt(np.mean((approx - f32) ** 2)) < 0.15 * np.sqrt(np.mean(f32 ** 2))
    assert out.tensors["embed.weight"]["shape"] == [104, 128]  # vocab growth handled
    assert out.tensors["odd.weight"]["kind"] == "raw"
    # applying twice gives byte-identical output
    P.apply_delta(bp, dp, op + "2")
    assert open(op, "rb").read() == open(op + "2", "rb").read()


def test_tampered_delta_is_rejected(tmp_path, pair):
    base_st, ft_st, _, _ = pair
    bp, dp = str(tmp_path / "b.mbp"), str(tmp_path / "d.mdp")
    P.pack_base(base_st, bp)
    P.pack_delta(bp, ft_st, dp)
    raw = bytearray(open(dp, "rb").read())
    raw[-5] ^= 0xFF
    open(dp, "wb").write(bytes(raw))
    with pytest.raises((P.IntegrityError, ValueError)):
        P.apply_delta(bp, dp, str(tmp_path / "o.mbp"))
    assert not os.path.exists(tmp_path / "o.mbp")
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]  # no leftovers


def test_wrong_base_is_rejected(tmp_path, pair):
    base_st, ft_st, _, _ = pair
    bp, dp = str(tmp_path / "b.mbp"), str(tmp_path / "d.mdp")
    P.pack_base(base_st, bp)
    P.pack_delta(bp, ft_st, dp)
    other = save(tmp_path / "other.st", make_base(np.random.default_rng(99)))
    P.pack_base(other, str(tmp_path / "other.mbp"))
    with pytest.raises(P.IntegrityError, match="different base"):
        P.apply_delta(str(tmp_path / "other.mbp"), dp, str(tmp_path / "o.mbp"))


def test_tampered_base_detected_by_verify(tmp_path, pair):
    base_st = pair[0]
    bp = str(tmp_path / "b.mbp")
    P.pack_base(base_st, bp)
    raw = bytearray(open(bp, "rb").read())
    raw[-3] ^= 0x01
    open(bp, "wb").write(bytes(raw))
    with pytest.raises(P.IntegrityError):
        P.Pack(bp).verify()


def test_small_low_rank_finetune_compresses_well(tmp_path):
    rng = np.random.default_rng(5)
    big = {"w%d" % i: rng.standard_normal((512, 512)).astype(np.float32) * 0.05 for i in range(4)}
    ft = finetune_of(big, rng, lr=0.02, vocab_grow=0)
    b, f = save(tmp_path / "b.st", big), save(tmp_path / "f.st", ft)
    P.pack_base(b, str(tmp_path / "b.mbp"))
    P.pack_delta(str(tmp_path / "b.mbp"), f, str(tmp_path / "d.mdp"))
    ratio = os.path.getsize(tmp_path / "b.mbp") / os.path.getsize(tmp_path / "d.mdp")
    assert ratio > 5, ratio


def test_measure_reports(pair):
    base_st, ft_st, _, _ = pair
    rep = measure(base_st, ft_st, G, svd_rank=4, log=lambda *_: None)
    s = rep["summary"]
    assert 0 < s["moved_1pct"] <= 1
    assert 0 < s["codes_changed_on_base_grid"] < 1
    assert 0.5 < s["update_cosine_on_base_grid"] <= 1
    q = next(r for r in rep["tensors"] if r["name"] == "layers.0.attn.q.weight")
    assert q["energy_rank4"] > 0.99  # rank-4 update recovered


def test_cli_round_trip(tmp_path, pair, capsys):
    base_st, ft_st, _, _ = pair
    bp, dp, op = (str(tmp_path / n) for n in ("b.mbp", "d.mdp", "o.mbp"))
    assert main(["pack-base", base_st, bp]) == 0
    assert main(["pack", bp, ft_st, dp, "--id", "ft"]) == 0
    assert main(["apply", bp, dp, op]) == 0
    assert main(["verify", op]) == 0
    assert main(["export", op, str(tmp_path / "o.safetensors")]) == 0
    assert main(["measure", base_st, ft_st]) == 0
    assert main(["apply", op, dp, str(tmp_path / "x.mbp")]) == 1  # wrong base -> error code


def test_both_codecs_decode_identically():
    rng = np.random.default_rng(21)
    b = rng.standard_normal((32, 128)).astype(np.float32)
    f = b + 0.1 * rng.standard_normal(b.shape).astype(np.float32)
    qB, sB = Q.quantize(b, G)
    outs = [Q.grid_apply(qB, sB, Q.grid_encode(qB, sB, f, G, codec=c), G) for c in Q.CODECS]
    assert all(np.array_equal(outs[0][i], outs[1][i]) for i in (0, 1))


def test_decompression_bomb_rejected():
    with pytest.raises(ValueError):
        Q.unz(Q.z(b"\0" * 100_000, "lzma"), 1000)
    with pytest.raises(ValueError):
        Q.unz(Q.z(b"\0" * 100_000, "zlib"), 1000)


def test_signatures(tmp_path, pair):
    pytest.importorskip("cryptography")
    from deltapack import sign as S
    base_st, ft_st, _, _ = pair
    bp, dp = str(tmp_path / "b.mbp"), str(tmp_path / "d.mdp")
    P.pack_base(base_st, bp)
    P.pack_delta(bp, ft_st, dp)
    pub = S.keygen(str(tmp_path / "k.pem"), str(tmp_path / "k.pub"))
    with pytest.raises(ValueError, match="not signed"):
        S.verify_signature(dp)
    S.sign_pack(dp, str(tmp_path / "k.pem"))
    assert S.verify_signature(dp, pub) == pub
    P.verify_delta(dp)
    P.apply_delta(bp, dp, str(tmp_path / "o.mbp"))  # still applies after re-write
    other = S.keygen(str(tmp_path / "o.pem"), str(tmp_path / "o.pub"))
    with pytest.raises(ValueError, match="untrusted"):
        S.verify_signature(dp, other)
    st.rewrite_metadata(dp, {"target_id": "evil"})  # tamper with the manifest
    with pytest.raises(ValueError, match="bad signature"):
        S.verify_signature(dp)
    assert main(["verify", dp]) == 0


def test_fingerprint_compare_tolerance():
    from deltapack.quality import compare
    a = {"version": 1, "topk": 5, "prompts": 1, "ids": [[[1, 2, 3, 4, 5]] * 10]}
    b = {"version": 1, "topk": 5, "prompts": 1, "ids": [[[1, 2, 3, 4, 9]] * 9 + [[7, 2, 3, 4, 5]]]}
    r = compare(a, b)
    assert r["ok"] and r["top1"] == 0.9
    c = {"version": 1, "topk": 5, "prompts": 1, "ids": [[[9, 8, 7, 6, 0]] * 10]}
    assert not compare(a, c)["ok"]


def test_grid4_rescales_shrunken_groups():
    from deltapack import quant as Q
    rng = np.random.default_rng(11)
    b = rng.standard_normal((32, 256)).astype(np.float32)
    qB, sB = Q.quantize(b, 64)
    small = b + 0.01 * rng.standard_normal(b.shape).astype(np.float32)
    esc, _ = Q.grid_plan(sB, small, 64)
    assert not esc.any()                      # a small change keeps the base grid
    part = b.copy()
    part[:2] *= 0.5                            # a few shrunken rows: the tensor as a whole did not
    assert not Q.grid_plan(sB, part, 64, own_escape=0)[0].any()
    # ... but those rows' own scales fit them much better: v1.7 escapes them
    esc = Q.grid_plan(sB, part, 64)[0]
    assert esc[:2].all() and not esc[2:].any()
    shrunk = 0.5 * b                           # in range, but the base grid is too coarse
    assert not Q.grid_plan(sB, shrunk, 64, rescale=0, own_escape=0)[0].any()
    esc, smap = Q.grid_plan(sB, shrunk, 64)
    assert esc.all()
    q, s = Q.grid_apply(qB, sB, Q.grid_encode(qB, sB, shrunk, 64), 64)
    rms = lambda x: float(np.sqrt(np.mean(np.square(x.astype(np.float32) - shrunk))))
    err = rms(Q.dequant(q, s, 64))
    err_old = rms(Q.dequant(*Q.grid_apply(qB, sB, Q.grid_encode(
        qB, sB, shrunk, 64, plan=Q.grid_plan(sB, shrunk, 64, rescale=0, own_escape=0)), 64), 64))
    assert err < 0.6 * err_old
