"""Training often moves weights by a small part of a 4-bit step. All of that change has to
arrive on average, although the base's grid has few weights near a rounding edge (SPEC §3.2)."""
import json

import numpy as np
import pytest

import deltapack as dp
from deltapack import hw
from deltapack import pack as P
from deltapack import quant as Q
from deltapack import st

UP = "model.layers.0.mlp.up_proj.weight"


def noise(rng, shape, scale=0.05):
    return rng.standard_normal(shape).astype(np.float32) * np.float32(scale)


def write(path, w):
    st.write(str(path), {UP: ("F32", w.shape, np.ascontiguousarray(w, "<f4").tobytes())})
    return str(path)


def grid(w):
    q, s = Q.quantize(w, 32)
    return q, s, np.repeat(np.abs(s.astype(np.float32)), 32, axis=1)      # step per weight


def move(rng, w, steps):
    """Every weight moves by about `steps` of its 4-bit step, up or down."""
    return w + noise(rng, w.shape, steps) * grid(w)[2]


def value(streams, q, s):
    return Q.dequant(*Q.grid_apply(q, s, streams, 32), 32).astype(np.float32)


def arrives(result, start, change):
    """Average share of the change that is in the result: 1 is all of it."""
    return float(((result - start) * change).sum(dtype="f8") / np.square(change, dtype="f8").sum())


@pytest.fixture
def layer():
    rng = np.random.default_rng(0)
    w = noise(rng, (1024, 512))
    return rng, w, *grid(w)


@pytest.mark.parametrize("steps", [0.003, 0.01, 0.03, 0.1])
def test_small_changes_arrive_in_full(layer, steps):
    rng, w, q, s, step = layer
    f = move(rng, w, steps)
    start = Q.dequant(q, s, 32).astype(np.float32)
    old = value(Q.grid_encode(q, s, f, 32), q, s)
    new = value(Q.grid_encode(q, s, f, 32, src=w), q, s)
    assert arrives(old, start, f - w) < 0.8                    # what this is about
    assert 0.88 < arrives(new, start, f - w) < 1.12
    error = [np.square(x - f, dtype="f8").sum() for x in (old, new)]
    assert error[1] < 1.01 * error[0]
    own = np.repeat(Q.grid_plan(s, f, 32, qB=q)[0], 32, axis=1)         # groups with a new step
    near = np.abs(new - f) / step
    assert near[(np.abs(f / step) < 7) & ~own].max() < 0.5 + Q.MAX_PUSH + 1e-3


def test_big_changes_are_rounded_as_before(layer):
    rng, w, q, s, step = layer
    f = move(rng, w, 1.5)
    old, new = (value(Q.grid_encode(q, s, f, 32, **k), q, s) for k in ({}, {"src": w}))
    assert np.mean(old != new) < 0.02
    assert np.abs(new - old).max() <= 1.001 * max(step.max(), np.abs(old).max() / 7)


def test_only_weights_that_changed_are_stored(layer):
    rng, w, q, s, _ = layer
    f, some = w.copy(), rng.random(w.shape) < 0.2
    f[some] = move(rng, w, 0.05)[some]
    new, _ = Q.grid_apply(q, s, Q.grid_encode(q, s, f, 32, src=w), 32)
    assert 0 < np.count_nonzero(new != q) < 0.05 * some.sum()
    assert np.array_equal(new[~some], q[~some])
    assert not Q.unz(Q.grid_encode(q, s, w, 32, src=w)["mask"], w.size).strip(b"\0")


def test_pruned_weights_do_not_disturb_the_others(layer):
    """Zeros sit exactly on the grid. Counted in, they would push the rest too far."""
    rng, w, *_ = layer
    kept = rng.random(w.shape) < 0.4
    w = np.where(kept, w, 0).astype(np.float32)
    q, s, _ = grid(w)
    f = np.where(kept, move(rng, w, 0.03), 0).astype(np.float32)
    new = value(Q.grid_encode(q, s, f, 32, src=w), q, s)
    assert 0.85 < arrives(new, Q.dequant(q, s, 32).astype(np.float32), f - w) < 1.15
    assert not new[~kept].any()


def test_clipped_weights_round_to_the_nearest_code(layer):
    """The largest of a group may lie beyond the last code, 7: it moves from where it is."""
    rng, w, q, s, _ = layer
    f = move(rng, w, 0.3)
    x, y = (Q._groups(v, 32) / s.astype(np.float32)[..., None] for v in (w, f))
    esc = Q.grid_plan(s, f, 32, qB=q)[0]
    new = Q._groups(Q.grid_apply(q, s, Q.grid_encode(q, s, f, 32, src=w), 32)[0], 32)
    beyond = ((x > 7.6) | (x < -8.6)) & ~esc[..., None]
    assert beyond.sum() > 100
    want = np.clip(np.rint(y), -8, 7)
    assert np.abs(new - want)[beyond].max() <= 1 and np.mean((new != want)[beyond]) < 0.05


def test_a_tiny_tensor_or_a_few_changes_round_as_before(layer):
    rng, w, q, s, _ = layer
    small, f = w[:8, :64], move(rng, w, 0.05)
    for b, g in ((small, f[:8, :64]), (w, np.where(np.arange(w.size).reshape(w.shape) < 900, f, w))):
        q0, s0, _ = grid(b)
        assert Q.grid_encode(q0, s0, g, 32, src=b) == Q.grid_encode(q0, s0, g, 32)


def test_the_result_does_not_depend_on_the_machine(layer, monkeypatch):
    rng, w, q, s, _ = layer
    f = move(rng, w, 0.05)
    whole = Q.grid_encode(q, s, f, 32, src=w)
    for cores, piece in ((1, 5000), (3, 100_000), (16, 1 << 30)):
        monkeypatch.setattr(hw, "threads", lambda: cores)
        monkeypatch.setattr(Q, "MOVE_PIECE", piece)
        assert Q.grid_encode(q, s, f, 32, src=w) == whole


def test_codes_that_are_not_the_nearest_are_left_to_the_old_rule(layer):
    """A calibrated base rounds many weights the other way on purpose."""
    rng, w, q, s, _ = layer
    f = move(rng, w, 0.05)
    other = np.clip(q + (rng.random(q.shape) < 0.2), -8, 7).astype(np.int8)
    assert Q.grid_encode(other, s, f, 32, src=w) == Q.grid_encode(other, s, f, 32)


def test_original_weights_of_another_shape_are_an_error(layer):
    _, w, q, s, _ = layer
    with pytest.raises(ValueError):
        Q.grid_encode(q, s, w, 32, src=w[:512])


# ------------------------------------------------------------------ whole packs

@pytest.fixture
def packs(tmp_path):
    rng = np.random.default_rng(1)
    w = noise(rng, (1024, 512))
    f = move(rng, w, 0.03)
    base = str(tmp_path / "b.mbp")
    P.pack_base(write(tmp_path / "b.safetensors", w), base)
    write(tmp_path / "f.safetensors", f)
    return tmp_path, rng, base, w, f


def kind(path):
    return json.loads(st.SafeFile(path).metadata["tensors"])[UP]["kind"]


def delta(packs, name, parent, src, ft, **kw):
    out = str(packs[0] / f"{name}.mdp")
    P.pack_delta(parent, str(packs[0] / f"{ft}.safetensors"), out,
                 base_weights=src and str(packs[0] / f"{src}.safetensors"), **kw)
    P.verify_delta(out)
    return out


@pytest.mark.parametrize("kw", [dict(method="auto"), dict(method="grid4"), dict(method="auto-v2")])
def test_a_delta_carries_the_whole_change(packs, kw):
    _, _, base, w, f = packs
    d = delta(packs, "d", base, "b", "f", **kw)
    assert kind(d) == "grid4"
    v = P.Applied(base, d)
    v.verify()
    assert 0.88 < arrives(v.tensor_f32(UP), P.Pack(base).tensor_f32(UP), f - w) < 1.12


def test_without_the_original_weights_nothing_changes(packs):
    _, _, base, w, f = packs
    v = P.Applied(base, delta(packs, "d", base, None, "f"))
    b = P.Pack(base)
    assert np.array_equal(v.q4g(UP)[0].reshape(w.shape),
                          Q.grid_apply(*b.q4g(UP), Q.grid_encode(*b.q4g(UP), f, 32), 32)[0])
    assert arrives(v.tensor_f32(UP), b.tensor_f32(UP), f - w) < 0.8


def test_chains_carry_every_change(packs):
    folder, rng, base, w, f = packs
    g = f.copy()
    g[:512] = move(rng, f, 0.03)[:512]                  # the second step moves half the rows
    write(folder / "g.safetensors", g)
    first = P.Applied(base, delta(packs, "d1", base, "b", "f"))
    second = P.Applied(first, delta(packs, "d2", first, "f", "g"))
    second.verify()
    a, b = first.tensor_f32(UP), second.tensor_f32(UP)
    assert np.array_equal(a[512:], b[512:])             # unmoved rows stay as they were
    assert 0.85 < arrives(b[:512], a[:512], (g - f)[:512]) < 1.15
    assert 0.85 < arrives(b, P.Pack(base).tensor_f32(UP), g - w) < 1.15


def test_a_stack_of_unmerged_layers_is_flattened_as_before(packs):
    folder, _, base, w, f = packs
    low = w + (np.outer(np.arange(1024) % 7 - 3, np.arange(512) % 5 - 2) * 2e-3).astype(np.float32)
    write(folder / "low.safetensors", low)
    write(folder / "g.safetensors", low + (f - w))
    first = P.Applied(base, delta(packs, "d1", base, "b", "low", method="lowrank"))
    assert kind(first.d.path if hasattr(first.d, "path") else str(folder / "d1.mdp")) == "lowrank"
    d2, d3 = (delta(packs, n, first, src, "g", method="grid4") for n, src in (("d2", "low"), ("d3", None)))
    assert P.Applied(first, d2).root == P.Applied(first, d3).root


def test_make_uses_it(packs):
    folder, _, base, w, f = packs
    d = dp.make(base, str(folder / "f.safetensors"), str(folder / "m.mdp"),
                base_weights=str(folder / "b.safetensors"), quiet=True)
    assert 0.88 < arrives(P.Applied(base, d).tensor_f32(UP), P.Pack(base).tensor_f32(UP), f - w) < 1.12


@pytest.mark.parametrize("kind", ["even", "uneven", "gaps", "one place", "steep"])
def test_the_curve_is_np_interp(kind):
    """A table instead of a search, the same bits."""
    rng = np.random.default_rng(4)
    n = 4096
    seen = {"even": rng.integers(900, 1100, n), "uneven": (1e5 * rng.random(n) ** 9).astype(int),
            "gaps": rng.integers(0, 50, n) * (rng.random(n) < 0.05),
            "one place": np.eye(1, n, 77, dtype=int)[0] * 1000,
            "steep": np.r_[10**9, rng.integers(0, 3, n - 1)]}[kind]
    share = np.concatenate([[0], np.cumsum(seen)]) / seen.sum()
    dist = np.linspace(0, 1, n + 1)
    x = np.concatenate([rng.random(100_000).astype(np.float32), share[:-1].astype(np.float32),
                        [0, np.nextafter(np.float32(1), np.float32(0)), np.nan]]).astype(np.float32)
    x = x[~(x >= 1)]
    got = Q._Curve(share, dist)(x)
    assert got.dtype == np.float32
    assert got.tobytes() == np.interp(x, share, dist).astype(np.float32).tobytes()
