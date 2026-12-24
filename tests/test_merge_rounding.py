"""A merged delta applies what was asked for, also where 4-bit codes can't hold it exactly
(SPEC §4.6, v1.14)."""
import json

import numpy as np
import pytest

from deltapack import combine as MG
from deltapack import pack as P
from deltapack import quant as Q
from deltapack import st
from conftest import save

UP, TABLE = "model.layers.0.mlp.up_proj.weight", "lm_head.weight"


def part(got, want):
    """How much of the change `want` is in `got`: 1 is all of it."""
    return float(np.vdot(got, want) / np.vdot(want, want))


@pytest.fixture
def lab(tmp_path):
    """A base pack, and deltas for it from a change of so many steps of the 4-bit grid."""
    rng = np.random.default_rng(5)
    w = {n: (rng.standard_normal((1024, 512)) * 0.05).astype(np.float32) for n in (UP, TABLE)}
    src, base = save(tmp_path / "b.safetensors", w), str(tmp_path / "b.mbp")
    P.pack_base(src, base)
    pack = P.Pack(base)
    assert (pack.tensors[UP]["kind"], pack.tensors[TABLE]["kind"]) == ("q4g", "q8g")
    step = float(np.median(np.abs(pack.q4g(UP)[1])))

    class Lab:
        start = {n: pack.tensor_f32(n).astype(np.float32) for n in w}
        size = np.repeat(np.abs(pack.q4g(UP)[1].astype(np.float32)), 32, axis=1)   # of a step

        def delta(self, name, steps, method="grid4", which=(UP,), rank=None):
            f = dict(w)
            for n in which:
                d = rng.standard_normal(w[n].shape)
                if rank:
                    d = rng.standard_normal((1024, rank)) @ rng.standard_normal((rank, 512)) / rank ** .5
                f[n] = (w[n] + d * steps * step).astype(np.float32)
            out = str(tmp_path / f"{name}.mdp")
            P.pack_delta(base, save(tmp_path / f"{name}.safetensors", f), out, method=method,
                         base_weights=src)
            return out

        def value(self, delta, n=UP):
            return P.Applied(base, delta).tensor_f32(n).astype(np.float32)

        def change(self, delta, n=UP):
            return self.value(delta, n) - self.start[n]

        def on_grid(self, *deltas):
            """Weights whose group keeps the base's step in all of these."""
            old = pack.q4g(UP)[1]
            return np.repeat(np.all([P.Applied(base, d).q4g(UP)[1] == old for d in deltas], axis=0),
                             32, axis=1)

        def merge(self, name, deltas, strengths=None):
            out = str(tmp_path / f"{name}.mdp")
            self.result = MG.merge(base, deltas, out, strengths=strengths)
            return out

        def kind(self, delta, n=UP):
            return json.loads(st.SafeFile(delta).metadata["tensors"])[n]["kind"]
    return Lab()


@pytest.mark.parametrize("steps", [0.03, 0.3, 1.5])
def test_one_delta_at_a_strength(lab, steps):
    d = lab.delta("d", steps)
    full = lab.change(d)
    for a in (0.1, 0.25, 0.5, 0.75, 0.9, 1.5, -0.25):
        m = lab.merge(f"m{a}", [d], [a])
        assert lab.kind(m) == "grid4"
        assert abs(part(lab.change(m), full) - a) < 0.03, a
        assert not lab.result["lost"]


@pytest.mark.parametrize("strengths", [None, [0.75, 0.5]])
def test_a_low_rank_change_next_to_a_few_new_codes_is_exact(lab, strengths):
    codes, small = lab.delta("codes", 0.03), lab.delta("small", 0.05, method="lowrank", rank=4)
    m = lab.merge("m", [codes, small], strengths)
    a, b = strengths or (1, 1)
    want = a * lab.change(codes) + b * lab.change(small)
    assert lab.kind(m) == "lowrank+sparse"
    assert np.abs(lab.change(m) - want).max() < 0.03 * lab.size.max()          # fp16 rounding


def test_a_small_low_rank_change_next_to_many_new_codes(lab):
    codes = lab.delta("codes", 0.3)
    for steps in (0.02, 0.1, 0.5):
        small = lab.delta(f"small{steps}", steps, method="lowrank", rank=4)
        m = lab.merge(f"m{steps}", [codes, small])
        assert lab.kind(m) == "grid4"
        assert abs(part(lab.change(m) - lab.change(codes), lab.change(small)) - 1) < 0.12, steps


def test_two_deltas_at_strengths(lab):
    d1, d2 = lab.delta("d1", 0.1), lab.delta("d2", 0.2)
    x, y = lab.change(d1), lab.change(d2)
    got = lab.change(lab.merge("m", [d1, d2], [0.75, 0.4]))
    a, b = np.linalg.lstsq(np.stack([x.ravel(), y.ravel()], 1), got.ravel(), rcond=None)[0]
    assert abs(a - 0.75) < 0.03 and abs(b - 0.4) < 0.03


def test_whole_steps_are_kept_exactly(lab):
    """Two 4-bit deltas at strength 1 add up in whole steps: nothing to share out."""
    d1, d2 = lab.delta("d1", 0.1), lab.delta("d2", 0.1)
    for deltas, strengths, want in (([d1, d2], None, lab.change(d1) + lab.change(d2)),
                                    ([d1], [2.0], 2 * lab.change(d1))):
        m = lab.merge(f"m{len(deltas)}", deltas, strengths)
        ok = lab.on_grid(m, *deltas) & (np.abs((lab.start[UP] + want) / lab.size) < 7.1)
        assert ok.mean() > 0.8
        # tensors are read as fp16, which is off by up to 0.0002 here; a step is about 0.02
        np.testing.assert_allclose(lab.change(m)[ok], want[ok], atol=5e-4)


def test_a_weight_lands_on_a_neighbouring_code(lab):
    d = lab.delta("d", 0.3)
    want = lab.start[UP] + 0.4 * lab.change(d)
    m = lab.merge("m", [d], [0.4])
    got, ok = lab.value(m), lab.on_grid(m, d) & (np.abs(want / lab.size) < 7.1)
    assert ok.mean() > 0.7
    assert (np.abs(got - want) / lab.size)[ok].max() < 1
    still = ok & (lab.change(d) == 0)
    assert still.mean() > 0.5 and np.array_equal(got[still], lab.start[UP][still])


def test_an_8_bit_table_at_a_strength(lab):
    d = lab.delta("d", 0.03, which=(UP, TABLE))
    full = lab.change(d, TABLE)
    assert lab.kind(d, TABLE) == "grid8" and np.any(full)
    for a in (0.25, 0.75):
        m = lab.merge(f"m{a}", [d], [a])
        assert lab.kind(m, TABLE) == "grid8"
        assert abs(part(lab.change(m, TABLE), full) - a) < 0.03, a


def test_the_same_merge_gives_the_same_file(lab, tmp_path):
    d = lab.delta("d", 0.1)
    roots = {P.Applied(str(tmp_path / "b.mbp"), lab.merge(f"m{i}", [d], [0.7])).root for i in (1, 2)}
    assert len(roots) == 1


def test_shared_steps():
    y = np.concatenate([np.full(1000, 2.25), np.full(1000, -1.1), np.arange(-8, 8.), [3.0000004]])
    c, n = Q.shared_steps(y)
    assert n == 2000
    assert c[:1000].sum() == pytest.approx(2250, abs=3) and set(c[:1000]) == {2, 3}
    assert c[1000:2000].sum() == pytest.approx(-1100, abs=3) and set(c[1000:2000]) == {-2, -1}
    assert np.array_equal(c[2000:], [*range(-8, 8), 3])               # whole numbers stay
    assert c[:12].min() == 2 and c[:12].max() == 3                    # not all at one end
    half = [Q.shared_steps(y[:700]), Q.shared_steps(y[700:], 700)]     # in two parts: the same
    assert np.array_equal(np.concatenate([c for c, _ in half]), c)


def test_on_a_parent_that_has_a_layer(tmp_path):
    """A 4-bit delta for such a parent replaces the layer by plain codes. At a strength, part
    of the layer stays, and the codes have to hold that too."""
    rng = np.random.default_rng(9)
    noise = lambda k: (rng.standard_normal((1024, 512)) * 0.05 * k).astype(np.float32)
    low = lambda: (rng.standard_normal((1024, 4)) @ rng.standard_normal((4, 512)) * 5e-4).astype(np.float32)
    w = noise(1)
    f1 = w + low()
    b, one, two = (save(tmp_path / f"{n}.safetensors", {UP: x})
                   for n, x in (("b", w), ("f1", f1), ("f2", f1 + noise(0.02))))
    base, d1, d2 = (str(tmp_path / n) for n in ("b.mbp", "d1.mdp", "d2.mdp"))
    P.pack_base(b, base)
    P.pack_delta(base, one, d1, method="lowrank", base_weights=b)
    parent = P.Applied(base, d1)
    P.pack_delta(parent, two, d2, method="grid4", base_weights=one)
    p, a = (v.tensor_f32(UP).astype(np.float32) for v in (parent, P.Applied(parent, d2)))
    assert parent.tensors[UP]["kind"] == "q4g+lowrank"
    for strength in (0.25, 0.75):
        out = str(tmp_path / f"m{strength}.mdp")
        MG.merge(parent, [d2], out, strengths=[strength])
        got = P.Applied(parent, out).tensor_f32(UP) - p
        assert abs(part(got, a - p) - strength) < 0.03, strength
