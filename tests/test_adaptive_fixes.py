"""Merging the adaptive kinds, base packs without a source hash, and KL limits that
4-bit packs can't reach."""
import importlib
import os
import pkgutil
import types
from pathlib import Path

import numpy as np
import pytest

import deltapack as dp
from deltapack import adaptive as A, pack as P, st
from test_adaptive import OPT, matrix
from test_regressions import model


def make(t, base, src, name, weights, method="auto-v2", **kw):
    ft = model(t / name, weights)
    return dp.make(base, ft, str(t / f"{name}.mdp"), method=method, base_weights=src,
                   opt=OPT, quiet=True, **kw)


def changed(x, positions, value):
    y = x.copy()
    y.ravel()[positions] += np.float32(value)
    return y


# ------------------------------------------------------------------ merge

@pytest.fixture
def pair(tmp_path):
    a = matrix()
    src = model(tmp_path / "source", {"w": a})
    return a, src, dp.base(src, str(tmp_path / "base.mbp"), quiet=True)


def test_merge_adds_sparse_updates_exactly(tmp_path, pair):
    a, src, base = pair
    d1 = make(tmp_path, base, src, "one", {"w": changed(a, [3, 700, 9000], .004)})
    d2 = make(tmp_path, base, src, "two", {"w": changed(a, [3, 811], .004)})   # 3 is in both
    out = dp.merge(base, d1, d2, out=str(tmp_path / "m.mdp"), strength=[1, .5], quiet=True)
    v = dp.open(base, out)
    assert v.dtensors["w"]["kind"] == "sparse"
    want = np.zeros(a.size, np.float32)
    want[[700, 9000]], want[811], want[3] = .004, .002, .006
    np.testing.assert_allclose(v.delta_f32("w").ravel(), want, atol=1e-5)


def test_merge_adds_lowrank_and_hybrid_updates_exactly(tmp_path, pair):
    a, src, base = pair
    r = np.random.default_rng(4)
    def rank1():
        return (r.normal(0, .02, (a.shape[0], 1)) @ r.normal(0, .1, (1, a.shape[1]))).astype("f")
    d1 = make(tmp_path, base, src, "one", {"w": a + rank1()}, "lowrank")
    d2 = make(tmp_path, base, src, "two", {"w": changed(a + rank1(), [5, 77], .3)}, "lowrank+sparse")
    d3 = make(tmp_path, base, src, "three", {"w": changed(a, [77, 4000], .004)}, "sparse")
    views = [dp.open(base, d).delta_f32("w") for d in (d1, d2, d3)]
    v = dp.open(base, dp.merge(base, d1, d2, d3, out=str(tmp_path / "m.mdp"), quiet=True))
    assert v.dtensors["w"]["kind"] == "lowrank+sparse"
    np.testing.assert_allclose(v.delta_f32("w"), sum(views), atol=2e-4)


def test_merge_keeps_a_small_change_next_to_a_replaced_block(tmp_path, pair):
    a, src, base = pair
    block = a.copy()
    block[7, 32:64] = np.random.default_rng(2).normal(0, .1, 32)
    d1 = make(tmp_path, base, src, "one", {"w": block}, "sparse_blocks")
    d2 = make(tmp_path, base, src, "two", {"w": changed(a, [5, 4000], .004)})
    b, x, y = (dp.open(base, *d).tensor_f32("w") for d in ((), (d1,), (d2,)))
    v = dp.open(base, dp.merge(base, d1, d2, out=str(tmp_path / "m.mdp"), quiet=True))
    np.testing.assert_allclose(v.tensor_f32("w"), x + y - b, atol=2e-4)


def test_merge_copies_what_only_one_delta_changes(tmp_path):
    a = matrix()
    names = ("lm_head.weight", "row", "signs", "raw", "small")
    src = model(tmp_path / "source", {n: a for n in names})
    base = dp.base(src, str(tmp_path / "base.mbp"), quiet=True)
    signs = a + .003 * np.sign(np.random.default_rng(1).normal(size=a.shape)).astype("f")
    row = a.copy()
    row[5] *= -3
    first = {n: a for n in names}
    d1 = make(tmp_path, base, src, "one", dict(first, **{
        "lm_head.weight": np.vstack((a, a[:2] * 2)), "row": row, "signs": signs}))
    d2 = make(tmp_path, base, src, "two", dict(first, raw=matrix(9), small=changed(a, [8], .004)),
              target_size="200KB")
    v1, v2 = dp.open(base, d1), dp.open(base, d2)
    assert {n: v1.dtensors[n]["kind"] for n in names[:3]} == {
        "lm_head.weight": "append_rows", "row": "replace_rows", "signs": "sign1"}
    assert v2.dtensors["raw"]["kind"] == "raw"
    out = dp.merge(base, d1, d2, out=str(tmp_path / "m.mdp"), quiet=True)
    v = dp.open(base, out)
    for n, one in zip(names, (v1, v1, v1, v2, v2)):
        assert v.dtensors[n] == one.dtensors[n]
        np.testing.assert_array_equal(v.tensor_f32(n), one.tensor_f32(n))


def test_merge_says_when_4_bit_codes_lose_a_change(tmp_path, pair, capfd):
    a, src, base = pair
    q, s = P.Pack(base).q4g("w")
    s = np.repeat(s.astype(np.float32), 32, axis=1)
    r = np.random.default_rng(6)
    one = make(tmp_path, base, src, "one", {"w": a + .002 * np.sign(r.normal(size=a.shape)).astype("f")},
               "sign1")
    # A second change that pushes weights with the last codes further out: nothing can hold it.
    out = np.where(q == 7, .3 * s, np.where(q == -8, -.3 * s, 0))
    two = make(tmp_path, base, src, "two", {"w": (a + out).astype("f")}, "sparse")
    for d, lost in ((one, False), (two, True)):
        capfd.readouterr()
        dp.merge(base, one, d, out=str(tmp_path / f"{lost}.mdp"))
        assert ("can't be stored in 4-bit codes" in "".join(capfd.readouterr())) == lost


# --------------------------------------------- base packs made before 0.5.1

def without_source_hash(path, out):
    f = st.SafeFile(path)
    meta = {k: v for k, v in f.metadata.items() if k != "source_weights_sha256"}
    w = st.Writer(out)
    for n in f.entries:
        w[n] = np.frombuffer(f.get_bytes(n), "u1")
    w.close(meta)
    f.close()
    return out


def test_auto_v2_finds_original_weights_for_an_older_base_pack(tmp_path, pair, monkeypatch):
    a, src, base = pair
    monkeypatch.chdir(tmp_path)             # a pack made from a folder records its name
    old = without_source_hash(base, str(tmp_path / "old.mbp"))
    ft = model(tmp_path / "ft", {"w": changed(a, [3, 700], .004)})
    d = dp.make(old, ft, str(tmp_path / "d.mdp"), method="auto-v2", opt=OPT, quiet=True)
    assert dp.info(d)["kinds"] == {"sparse": 1}


def test_auto_v2_says_when_it_works_without_original_weights(tmp_path, pair, capfd, monkeypatch):
    a, src, base = pair
    monkeypatch.chdir(tmp_path)
    Path(src).rename(tmp_path / "moved")
    ft = model(tmp_path / "ft", {"w": changed(a, [3, 700], .004)})
    dp.make(base, ft, str(tmp_path / "d.mdp"), method="auto-v2", opt=OPT)
    assert "original base weights not found" in "".join(capfd.readouterr())


# --------------------------------------------------------------- KL limits

@pytest.fixture
def lm(tmp_path):
    torch = pytest.importorskip("torch")
    from test_serve import _model

    def tweak(m):
        for n, p in m.named_parameters():
            if "layers.1" in n:
                p.add_(torch.randn(p.shape, generator=torch.Generator().manual_seed(1)) * p.std() * .5)
    src, ft = _model(tmp_path / "source", 10), _model(tmp_path / "target", 10, tweak)
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("hello world\nwhat is your name\n", encoding="utf-8")
    return dict(src=src, ft=ft, base=dp.base(src, str(tmp_path / "b.mbp"), quiet=True),
                kw=dict(base_weights=src, method="auto-v2", opt=OPT, quiet=True, eval_text=prompts))


def test_kl_limit_stops_at_the_base_packs_size(tmp_path, lm):
    out = str(tmp_path / "d.mdp")
    with pytest.raises(A.ConstraintError, match="scores KL .* base pack.*--target-size"):
        dp.make(lm["base"], lm["ft"], out, max_kl=0., **lm["kw"])
    assert not os.path.exists(out)
    # Asking for a larger file is still possible.
    dp.make(lm["base"], lm["ft"], out, max_kl=1e-9, target_size="10MB", **lm["kw"])
    assert os.path.getsize(out) > os.path.getsize(lm["base"])


def test_kl_check_needs_a_tokenizer_before_it_encodes(tmp_path, lm, monkeypatch):
    for f in Path(lm["ft"]).glob("*token*"):
        f.unlink()
    monkeypatch.setattr(A, "choices", lambda *a, **k: pytest.fail("encoding started"))
    with pytest.raises(ValueError, match="tokenizer"):
        dp.make(lm["base"], lm["ft"], str(tmp_path / "d.mdp"), max_kl=.1, **lm["kw"])


def test_kl_check_refuses_prompts_it_cannot_score(tmp_path, lm):
    lm["kw"]["eval_text"].write_text("hello\n", encoding="utf-8")       # one token
    with pytest.raises(ValueError, match="at least two tokens"):
        dp.make(lm["base"], lm["ft"], str(tmp_path / "d.mdp"), max_kl=.1, **lm["kw"])


def test_kl_check_closes_its_trial_file_when_it_stops(tmp_path, lm):
    f = os.path.join(lm["ft"], "model.safetensors")
    weights = {n: s.get(n).array.copy() for n, s in st.open_model(lm["ft"]).items()}
    st.write(f, dict(weights, extra=np.ones((4, 32), "f")))
    with pytest.raises(ValueError, match="does not match checkpoint at extra") as e:
        dp.make(lm["base"], lm["ft"], str(tmp_path / "d.mdp"), max_kl=.1, **lm["kw"])
    maps = Path("/proc/self/maps")          # Windows can't delete a file that is still mapped
    if maps.exists():
        assert "trial.mdp" not in maps.read_text()
    assert e.value


# ---------------------------------------------------------------- package

def test_no_function_hides_a_module():
    """`import deltapack.x as x` must give the module, so no dp.x function may share its name."""
    for m in pkgutil.iter_modules(dp.__path__):
        if m.name in ("__main__",):
            continue
        try:
            importlib.import_module(f"deltapack.{m.name}")
        except ImportError:                 # needs an optional package
            continue
        assert isinstance(getattr(dp, m.name), types.ModuleType), m.name
