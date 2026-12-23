"""Offline conformance and end-to-end tests for the adaptive encoder."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

import deltapack as dp
from deltapack import adaptive as A, cli, methods as M, pack as P, patches as X, quant as Q
from test_regressions import model

OPT = M.Options(max_rank=16, codec="zlib")


def matrix(seed=0, shape=(128, 256)):
    return np.random.default_rng(seed).normal(0, 0.05, shape).astype("f")


def pair(t, x, y, key="layer.weight", template=None):
    src = model(t / "source", {key: x})
    dest = model(t / "target", {key: y}, template)
    base = dp.base(src, str(t / "base.mbp"), quiet=True)
    return src, dest, base


def encode(t, paths, method="auto-v2", **kw):
    src, dest, base = paths
    delta = dp.make(base, dest, str(t / f"{method}.mdp"), method=method,
                    base_weights=src, quiet=True, opt=OPT, **kw)
    P.verify_delta(delta)
    v = dp.open(base, delta)
    v.verify()
    return delta, v


@pytest.mark.parametrize("key", ["layer.weight", "lm_head.weight"])
@pytest.mark.parametrize("method", X.INDEXED)
def test_indexed_golden(tmp_path, key, method):
    x = matrix()
    y = x.copy()
    if method == "append_rows":
        y = np.vstack((x, x[:4] * 2))
    elif method == "replace_rows":
        y[[0, -1]] *= -3
    else:
        y[1, 64:96] *= -2
        y[-1, -32:] *= 3
    paths = pair(tmp_path, x, y, key)
    delta, view = encode(tmp_path, paths, method)
    assert dp.info(delta)["kinds"] == {method: 1}
    expected = dp.open(dp.base(paths[1], str(tmp_path / "ref.mbp"), quiet=True))
    assert view.root == expected.root
    np.testing.assert_array_equal(view.tensor_f32(key), expected.tensor_f32(key))
    P.write_view(view, str(tmp_path / "baked.mbp"))
    baked = P.Pack(str(tmp_path / "baked.mbp"))
    baked.verify()
    assert baked.root == expected.root
    view.d.close()
    with open(delta, "r+b") as f:
        f.seek(-1, os.SEEK_END)
        byte = f.read(1)
        f.seek(-1, os.SEEK_END)
        f.write(bytes([byte[0] ^ 1]))
    with pytest.raises(dp.IntegrityError, match="payload"):
        P.verify_delta(delta)
    with pytest.raises(dp.IntegrityError, match="payload"):
        dp.open(paths[2], delta).verify()


def test_q8_vocab_auto_payload_and_changed_prefix(tmp_path):
    x = matrix(5, (4096, 512))
    y = np.vstack((x, x[:4] * 2))
    paths = pair(tmp_path, x, y, "lm_head.weight")
    delta, v = encode(tmp_path, paths)
    assert dp.info(delta)["kinds"] == {"append_rows": 1}
    assert sum(b - a for _, _, a, b in v.d.entries.values()) == 2176
    legacy = dp.make(paths[2], paths[1], str(tmp_path / "legacy.mdp"),
                     base_weights=paths[0], quiet=True)
    assert dp.open(paths[2], legacy).root == v.root
    assert os.stat(delta).st_size * 500 < os.stat(legacy).st_size
    y[0, 0] += 1
    dest = model(tmp_path / "changed", {"lm_head.weight": y})
    mixed = dp.make(paths[2], dest, str(tmp_path / "mixed.mdp"), method="auto-v2", quiet=True)
    assert dp.info(mixed)["kinds"] == {"q8g": 1}


@pytest.mark.parametrize("idx,count,limit", [([1, 1], 2, 3), ([2, 0], 2, 3),
                                            ([1, 3], 2, 3), ([0], 2, 3)])
def test_indices_fail_closed(idx, count, limit):
    with pytest.raises(ValueError, match="sparse"):
        X.indices(np.array(idx, "<u4").tobytes(), count, limit)


def test_candidates_and_torch_parity(tmp_path):
    rng = np.random.default_rng(212)
    a = rng.normal(0, .05, (256, 256)).astype("f")
    lr = (rng.normal(0, .1, (256, 1)) @ rng.normal(0, .1, (1, 256))).astype("f")
    spikes = np.zeros_like(a)
    spikes.ravel()[::200] = rng.normal(size=spikes.ravel()[::200].size) * .2
    row, block, sparse = a.copy(), a.copy(), a.copy()
    row[12] = rng.normal(size=256)
    block[55, 32:64] = rng.normal(size=32)
    sparse[0, 0] += .001
    target = {"sparse": sparse, "lowrank+sparse": a + lr + spikes, "lowrank": a + lr,
              "replace_rows": row, "sparse_blocks": block, "same": a,
              "sign1": a + .03 * np.sign(rng.normal(size=a.shape)).astype("f"),
              "q4g": a + rng.normal(size=a.shape).astype("f")}
    src = model(tmp_path / "source", {k: a for k in target})
    dest = model(tmp_path / "target", target)
    base = dp.base(src, str(tmp_path / "base.mbp"), quiet=True)
    _, v = encode(tmp_path, (src, dest, base))
    assert {k: tm["kind"] for k, tm in v.dtensors.items()} == {k: k for k in target}
    assert v.dtensors["lowrank+sparse"]["delta_meta"]["rank"] == 1
    np.testing.assert_allclose(v.delta_f32("lowrank+sparse"), target["lowrank+sparse"] - a,
                               atol=.008)
    check_torch(v, tmp_path)


def check_torch(v, t):
    torch = pytest.importorskip("torch")
    from deltapack import torch_backend as TB
    out = str(t / "baked.mbp")
    P.write_view(v, out)
    baked = P.Pack(out)
    baked.verify()
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        codes = np.arange(-8, 7, dtype="i1").reshape(3, 5)
        result = TB._unpack4(torch, Q.pack_nibbles(codes), codes.shape, device)
        np.testing.assert_array_equal(result.cpu().numpy(), codes)
        for view in (v, baked):
            sd = TB.state_dict(view, device)
            for name in sd:
                data = TB._packed4(view, name)
                if data is not None:
                    codes, scales, layers = data
                    q, s = view.q4g(name)
                    np.testing.assert_array_equal(TB._unpack4(torch, codes, q.shape, device).cpu(), q)
                    assert scales == s.astype("<f2").tobytes()
                    assert layers == view.layers(name)
                np.testing.assert_allclose(sd[name].cpu().float().numpy(),
                                           v.tensor_f32(name), rtol=.001, atol=1e-6)


def test_stacked_sparse_hybrid(tmp_path):
    a = matrix()
    b = a.copy()
    b[2, 7] += .25
    src, ft, base = pair(tmp_path, a, b)
    d1, _ = encode(tmp_path, (src, ft, base), "sparse")
    c = b + np.float32(.01)
    c[0, 0] -= .35
    dest = model(tmp_path / "c", {"layer.weight": c})
    d2 = dp.make(base, dest, str(tmp_path / "c.mdp"), on=(d1,), base_weights=ft,
                 method="lowrank+sparse", opt=OPT, quiet=True)
    v = dp.open(base, d1, d2)
    v.verify()
    assert [k for k, _, _ in v.layers("layer.weight")] == ["sparse", "lowrank+sparse"]
    np.testing.assert_allclose(v.delta_f32("layer.weight"), c - a, atol=2e-4)
    P.write_view(v, str(tmp_path / "baked.mbp"))
    P.Pack(str(tmp_path / "baked.mbp")).verify()


def test_budget_and_quality(tmp_path):
    x, y = matrix(), matrix(1)
    paths = pair(tmp_path, x, y, template="hello\n" * 1000)
    small, vs = encode(tmp_path, paths, target_size="32KiB")
    assert os.stat(small).st_size <= 32768
    assert vs.file_bytes("chat_template.jinja") == b"hello\n" * 1000
    initial = np.linalg.norm(vs.tensor_f32("layer.weight") - y)
    assert initial > 0
    vs.d.close()
    large, vl = encode(tmp_path, paths, target_size="150KB", optimize="quality")
    assert dp.info(large)["target_bytes"] == 150000
    np.testing.assert_array_equal(vl.tensor_f32("layer.weight"), y)
    vl.d.close()
    saved = Path(large).read_bytes()
    with pytest.raises(A.ConstraintError, match="too small"):
        encode(tmp_path, paths, target_size="5KB")
    assert Path(large).read_bytes() == saved
    assert not list(tmp_path.glob(".deltapack-*"))


def test_error_bound_on_inherited_tensor(tmp_path):
    a = matrix()
    paths = pair(tmp_path, a, a.copy())
    _, v = encode(tmp_path, paths, max_error=0)
    assert v.dtensors["layer.weight"]["kind"] == "raw"
    np.testing.assert_array_equal(v.tensor_f32("layer.weight"), a)
    with pytest.raises(A.ConstraintError):
        encode(tmp_path, paths, "full", max_error=0)


def test_size_units():
    assert A.parse_size("50MB") == 50_000_000
    assert A.parse_size("1.5 MiB") == 1_572_864
    for value in ["0", "nan", "10mbps", "-8", "3iB"]:
        with pytest.raises(ValueError):
            A.parse_size(value)


def test_cli_and_changed_parent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = matrix()
    src, dest, base = pair(tmp_path, a, a + 1)
    model(tmp_path / "source", {"layer.weight": a + 1})
    with pytest.raises(P.SourceMismatch):
        dp.make(base, dest, "bad.mdp", method="auto-v2", base_weights=src, quiet=True)
    assert cli.main(["make", base, dest, "-o", "good.mdp", "--target-size", "40KiB",
                     "--codec", "zlib", "-q"]) == 0
    assert dp.info("good.mdp")["method"] == "auto-v2"
    assert dp.info("good.mdp")["kinds"] != {"same": 1}
    dp.open(base, "good.mdp").verify()
    assert cli.main(["pack", base, dest, "too-small.mdp", "--target-size", "1"]) == 1
    assert not Path("too-small.mdp").exists()


def test_collection(tmp_path):
    a = matrix()
    b = a.copy()
    b[0, 1] += 1
    c = b.copy()
    c[1, 1] += 2
    models = [model(tmp_path / str(i), {"w": w}) for i, w in enumerate([a, b, c])]
    out = tmp_path / "collection"
    r = dp.collection(models, out, root=0, opt=OPT, quiet=True)
    assert [n["parent"] for n in r["models"]] == [None, 0, 1]
    assert r["total_bytes"] == sum(p.stat().st_size for p in out.glob("*.*p"))
    assert json.loads((out / "collection.json").read_text()) == r
    view = dp.open_collection(out, 2)
    np.testing.assert_allclose(view.delta_f32("w"), c - a, atol=1e-5)
    with pytest.raises(FileExistsError):
        dp.collection(models, out)
    out2 = tmp_path / "flat"
    assert cli.main(["collection", *models, "--root", models[0], "--max-depth", "1",
                     "--codec", "zlib", "-q", "-o", str(out2)]) == 0
    manifest = json.loads((out2 / "collection.json").read_text())
    assert [n["parent"] for n in manifest["models"]] == [None, 0, 0]
    assert manifest["total_bytes"] > r["total_bytes"]
    assert dp.collection(models, tmp_path / "auto", opt=OPT, quiet=True)["root"] in range(3)
    for limit in [dict(max_chain_bytes=r["models"][0]["bytes"]), dict(max_error=0),
                  dict(max_load_ms=0)]:
        with pytest.raises(A.ConstraintError):
            dp.collection(models, tmp_path / "reject", root=0, opt=OPT, quiet=True, **limit)
        assert not (tmp_path / "reject").exists()


def test_kl_and_hot_swap(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from test_serve import _model
    from deltapack import serve
    src = _model(tmp_path / "source", 10)
    def tweak(m):
        m.model.layers[1].self_attn.q_proj.weight[0, 0].add_(.5)
    dest = _model(tmp_path / "target", 10, tweak)
    base = dp.base(src, str(tmp_path / "b.mbp"), quiet=True)
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("hello world\nwhat is your name\n", encoding="utf-8")
    delta, v = encode(tmp_path, (src, dest, base), max_kl=.02, eval_text=prompts)
    metrics = dp.info(delta)
    assert 0 < metrics["kl"] <= .02
    assert metrics["eval_tokens"] == 4          # 2 + 4 tokens; a prompt's first isn't scored
    assert metrics["kinds"]["sparse"] == 1
    v.d.close()
    from deltapack.runtime import Runtime
    rt = Runtime(base, src, device="cpu")
    base_logits = rt.logits([[1, 3, 5]])
    assert rt.activate(delta)["tensors"] == 1
    updated = rt.logits([[1, 3, 5]])
    rt.rollback()
    torch.testing.assert_close(base_logits, rt.logits([[1, 3, 5]]))
    rt.load_adapter("sparse", delta)
    torch.testing.assert_close(updated, rt.logits([[1, 3, 5]], ["sparse"]), atol=1e-5, rtol=.001)
    previous = Path(delta).read_bytes()
    with pytest.raises(A.ConstraintError, match="quality gate"):
        encode(tmp_path, (src, dest, base), max_kl=0., eval_text=prompts, target_size="40KB")
    assert previous == Path(delta).read_bytes()
    server = serve.Server(base, [f"one={delta}", f"two={delta}"], device="cpu",
                          dtype=torch.float32, quiet=True)
    server.activate("one")
    reads = []
    original = serve.TB.tensor
    def counted(*args, **kw):
        reads.append(args[1])
        return original(*args, **kw)
    monkeypatch.setattr(serve.TB, "tensor", counted)
    server.activate("two")
    assert not reads
    server.activate("two", .5)
    assert len(reads) == 1


def test_calibration_and_sensitivity(tmp_path):
    from deltapack import tlm
    x = matrix(shape=(64, 64))
    y = matrix(2, (64, 64))
    src = model(tmp_path / "source", {"low": x, "sensitive": x})
    dest = model(tmp_path / "target", {"low": y, "sensitive": y})
    base = dp.base(src, str(tmp_path / "b.mbp"), quiet=True)
    calib = str(tmp_path / "inputs.npz")
    tlm.save_hessians(calib, {"low": np.eye(64), "sensitive": 500 * np.eye(64)}, {})
    delta = dp.make(base, dest, str(tmp_path / "test.mdp"), base_weights=src,
                    target_size="24KiB", calib=calib, opt=OPT, quiet=True)
    v = dp.open(base, delta)
    v.verify()
    assert "calibration" in v.meta
    assert v.dtensors["sensitive"]["kind"] == "raw"
    assert v.dtensors["low"]["kind"] != "raw"
    assert os.stat(delta).st_size <= 24 * 1024


def test_adaptive_add_delete_and_conv(tmp_path):
    x = matrix(shape=(96, 64)).reshape(96, 4, 4, 4)
    y = x.copy()
    y[-1, -1, -1, -1] += .4
    src = model(tmp_path / "base", {"conv": x, "old": x[0], "count": np.array([4], "<i8")})
    dest = model(tmp_path / "ft", {"conv": y, "new": x[0], "count": np.array([5], "<i8")})
    base = dp.base(src, str(tmp_path / "b.mbp"), quiet=True)
    _, v = encode(tmp_path, (src, dest, base))
    assert set(v.tensors) == {"conv", "new", "count"}
    assert v.raw("count") == np.array([5], "<i8").tobytes()
    assert v.tensor_f32("conv").shape == y.shape
    assert v.dtensors["conv"]["kind"] in {"sparse", "sparse_blocks"}
    assert v.dtensors["old"]["kind"] == "deleted"


def test_portable_vectors():
    q = np.array([[-8, -1, 0, 7], [7, 0, -1, -8]], dtype="i1")
    scales = np.array([[1., -2.], [.5, 4.]], dtype="<f2")
    data = X.encode("sparse_blocks", q, scales, 4, 2, np.array([0, 3]))
    assert data == {"idx": bytes.fromhex("00000000 03000000"),
                    "codes": bytes.fromhex("70 07"), "scales": bytes.fromhex("003c 0044")}
    tm = dict(kind="sparse_blocks", shape=[2, 4], bits=4, count=2)
    pos, codes, decoded = X.parts(tm, data, 2)
    np.testing.assert_array_equal(pos, [0, 3])
    np.testing.assert_array_equal(codes, [[-8, -1], [-1, -8]])
    np.testing.assert_array_equal(decoded, [[1.], [4.]])
    with pytest.raises(ValueError):
        X.parts(tm, dict(data, codes=b""), 2)
    residual = np.array([[0, 1, 0], [-.5, 0, 0]], dtype=np.float32)
    wire, meta = X.residual(residual)
    assert wire == {"idx": bytes.fromhex("01000000 03000000"), "val": bytes.fromhex("003c 00b8")}
    np.testing.assert_array_equal(M.decode("sparse", wire, (2, 3), meta), residual)


def test_absorb_zero_residual(tmp_path):
    x = matrix()
    src = model(tmp_path / "original", {"w": x})
    base = dp.base(src, str(tmp_path / "base.mbp"), quiet=True)
    delivered = dp.open(base).tensor_f32("w")
    dest = model(tmp_path / "fine-tune", {"w": delivered})
    opt = M.Options(absorb=True, codec="zlib")
    for method in ("lowrank", "auto-v2"):
        delta = dp.make(base, dest, str(tmp_path / f"{method}.mdp"), method=method,
                        base_weights=src, opt=opt, quiet=True)
        v = dp.open(base, delta)
        v.verify()
        np.testing.assert_array_equal(v.tensor_f32("w"), delivered)
    assert dp.info(delta)["kinds"] == {"same": 1}
