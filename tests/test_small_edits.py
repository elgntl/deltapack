"""auto-v2 must deliver the edit itself, not only weights that are close on average: a
small edit is far below 4-bit rounding error, so the overall error can't show its loss."""
import os

import numpy as np
import pytest

import deltapack as dp
from deltapack import methods as M, st
from test_adaptive import matrix
from test_regressions import model

OPT = M.Options(max_rank=16, codec="zlib")


def scattered(a, n, value, seed=3):
    """n single weights at random places: too many rows and columns for a low rank."""
    e = a.copy()
    e.ravel()[np.random.default_rng(seed).choice(a.size, n, replace=False)] += np.float32(value)
    return e


def edited(a, where, value):
    e = a.copy()
    e[where] += np.float32(value)
    return e


EDITS = {
    "row": lambda a: edited(a, 7, .002),
    "block": lambda a: edited(a, (7, slice(32, 64)), .003),
    "columns in a few rows": lambda a: edited(a, (slice(None, None, 9), slice(None, None, 50)), .004),
    "scattered weights": lambda a: scattered(a, 60, .004),
}


def lost(base, delta, before, after, name="w"):
    """Share of the edit's energy that doesn't arrive (0: all of it arrives). A tensor
    stored exactly has the edit too, and none of the base's rounding error."""
    wanted = after.astype("f2").astype("f") - before.astype("f2").astype("f")
    got = dp.open(base, delta, quiet=True).tensor_f32(name) - dp.open(base, quiet=True).tensor_f32(name)
    exact = dp.open(base, delta, quiet=True).tensor_f32(name) - after
    return float(min(np.sum((got - wanted) ** 2), np.sum(exact ** 2)) / np.sum(wanted ** 2))


@pytest.fixture
def source(tmp_path):
    a = matrix()
    src = model(tmp_path / "source", {"w": a})
    return a, src, dp.base(src, str(tmp_path / "base.mbp"), quiet=True)


def make(t, source, weights, name="tune", method="auto-v2", opt=OPT, **kw):
    _, src, base = source
    ft = model(t / name, {"w": weights} if isinstance(weights, np.ndarray) else weights)
    return dp.make(base, ft, str(t / f"{name}.mdp"), method=method, base_weights=src, opt=opt,
                   quiet=True, **kw)


@pytest.mark.parametrize("edit", EDITS)
@pytest.mark.parametrize("limits", [{}, {"max_error": .2}], ids=["plain", "max_error"])
def test_a_small_edit_arrives(tmp_path, source, edit, limits):
    a, _, base = source
    e = EDITS[edit](a)
    d = make(tmp_path, source, e, **limits)
    assert lost(base, d, a, e) < .02
    auto = make(tmp_path, source, e, "auto", "auto")
    assert os.path.getsize(d) < os.path.getsize(auto) + 400


def test_a_small_edit_arrives_when_the_base_error_is_absorbed(tmp_path, source):
    a, _, base = source
    e = edited(a, 7, .02)
    opt = M.Options(max_rank=16, codec="zlib", absorb=True)
    got = (dp.open(base, make(tmp_path, source, e, opt=opt), quiet=True).tensor_f32("w")
           - dp.open(base, quiet=True).tensor_f32("w"))
    # the base's rounding error moves too, so look only at the edit's own direction
    assert float(np.vdot(got, e - a) / np.vdot(e - a, e - a)) > .9


def test_a_dense_edit_stays_as_small_as_with_auto(tmp_path, source):
    a, _, base = source
    e = a + np.random.default_rng(8).normal(0, .02, a.shape).astype("f")
    auto, v2 = (make(tmp_path, source, e, m, m) for m in ("auto", "auto-v2"))
    assert os.path.getsize(v2) <= os.path.getsize(auto) + 100
    assert lost(base, v2, a, e) <= 1.1 * lost(base, auto, a, e)


# ------------------------------------------------------------------ with a size limit

@pytest.fixture
def several(tmp_path):
    before = {f"t{i}": matrix(i) for i in range(6)}
    src = model(tmp_path / "source", before)
    after = {n: scattered(a, 60, .0015, i) for i, (n, a) in enumerate(before.items())}
    source = before, src, dp.base(src, str(tmp_path / "base.mbp"), quiet=True)
    return source, after, os.path.getsize(make(tmp_path, source, after, "exact", "sparse"))


@pytest.mark.parametrize("extra", [300, 131_072 - 1000], ids=["tight", "roomy"])
def test_a_size_limit_pays_for_every_edit_first(tmp_path, several, extra):
    """The roomy limit has space for all six edits, or for one tensor stored exactly (which
    lowers the average error more) and only some of the edits."""
    source, after, size = several
    before, _, base = source
    d = make(tmp_path, source, after, target_size=size + extra)
    assert os.path.getsize(d) <= size + extra
    assert max(lost(base, d, before[n], after[n], n) for n in before) < .02


@pytest.mark.parametrize("optimize", ["quality", "size"])
def test_a_size_limit_too_small_for_every_edit_keeps_what_fits(tmp_path, several, optimize):
    source, after, size = several
    before, _, base = source
    d = make(tmp_path, source, after, target_size=size - 500, optimize=optimize)
    assert os.path.getsize(d) <= size - 500
    kept = [lost(base, d, before[n], after[n], n) < .02 for n in before]
    assert 1 <= sum(kept) < len(kept)
