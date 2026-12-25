"""Layers on a finer grid (SPEC §12): choosing, storing and reading them. NumPy only."""
import numpy as np
import pytest

from deltapack import fine, hw
from deltapack import quant as Q


def layer(m=96, n=128, change=0.4, group=32, eight=False, seed=0):
    """A fine-tuned layer and the codes of its base."""
    rng = np.random.default_rng(seed)
    b = rng.standard_normal((m, n)).astype(np.float32) * 0.02
    w = b + rng.standard_normal((m, n)).astype(np.float32) * 0.02 * change
    q, s = Q.quantize8(b) if eight else Q.quantize(b, group)
    return w, q, s, (32 if eight else group)


def encode(w, q, s, g, eight, price, rows=None, cols=None, links=None):
    l = fine.Layer(w, q, s, g, eight)
    l.matters(np.ones(len(w)) if rows is None else rows, np.ones(w.shape[1]) if cols is None else cols)
    c = l.choose(price)
    j, kl = l.encode(price, c, links)
    streams, meta = fine.pack(j)
    codes, scales = fine.apply(q, s, g, eight, fine.unpack(streams, meta["wide"], j.shape), c.grid)
    return Q.dequant(codes, scales, 32).astype(np.float32), sum(map(len, streams.values())), c, kl


@pytest.mark.parametrize("shape", [(1, 32), (3, 32), (7, 96), (700, 2048)])
@pytest.mark.parametrize("most", [0, 7, 9, 127, 255])
def test_differences_come_back(shape, most):
    rng = np.random.default_rng(1)
    j = rng.integers(-3, 4, shape).astype(np.int16) if most else np.zeros(shape, np.int16)
    j.reshape(-1)[::max(j.size // 9, 1)] = -most
    for x in (j, rng.integers(-most, most + 1, shape).astype(np.int16)):
        streams, meta = fine.pack(x)
        assert (fine.unpack(streams, meta["wide"], shape) == x).all()


def test_an_odd_number_of_differences():
    j = np.array([[1, -2, 9]], np.int16)
    streams, meta = fine.pack(j)
    assert (fine.unpack(streams, meta["wide"], j.shape) == j).all()


def test_broken_streams_are_refused():
    j = np.zeros((8, 64), np.int16)
    j[0, :2] = 200, -9
    streams, meta = fine.pack(j)
    with pytest.raises(ValueError):
        fine.unpack(streams, meta["wide"], (8, 96))
    for far in (np.empty(0, "<i2"), np.zeros(3, "<i2")):
        with pytest.raises(ValueError):
            fine.unpack({**streams, "far": Q.z(far.tobytes(), "lzma", "diff")}, meta["wide"], j.shape)
    w, q, s, g = layer(8, 64)
    with pytest.raises(ValueError, match="grid"):
        fine.apply(q, s, g, False, j, 3)
    with pytest.raises(ValueError, match="32"):
        fine.apply(q, np.repeat(s, 2, 1), 16, False, j, 2)


@pytest.mark.parametrize("eight", [False, True])
def test_a_lower_price_means_more_bytes_and_less_error(eight):
    w, q, s, g = layer(eight=eight, change=0.4)
    error, size = zip(*((float(np.square(r[0] - w).sum()), r[1]) for r in (
        encode(w, q, s, g, eight, p) for p in (1e-5, 1e-6, 1e-7, 1e-8))))
    assert list(error) == sorted(error, reverse=True) and list(size) == sorted(size), (error, size)


def test_better_than_new_4_bit_codes_in_fewer_bytes():
    w, q, s, g = layer(512, 512)
    streams = Q.grid_encode(q, s, w, g)
    now = float(np.square(Q.dequant(*Q.grid_apply(q, s, streams, g), g) - w).sum())
    got, size, *_ = encode(w, q, s, g, False, 3e-9)
    assert float(np.square(got - w).sum()) < 0.5 * now
    assert size < 0.95 * sum(map(len, streams.values()))


@pytest.mark.parametrize("group", [32, 64])
def test_what_is_expected_is_what_comes_out(group):
    w, q, s, g = layer(256, 256, group=group)
    got, size, c, kl = encode(w, q, s, g, False, 1e-8)
    true = float(np.square(got - w).sum()) / len(w)        # importance 1/total, see smooth()
    assert true == pytest.approx(kl, rel=0.02) and true == pytest.approx(c.kl, rel=0.05)
    assert size == pytest.approx(c.size, rel=0.1)


def test_a_change_arrives_in_full():
    """Differences of 0 are cheap, but they must not eat a part of every change."""
    w, q, s, g = layer(512, 256, change=0.15)
    old = Q.dequant(q, s, g).astype(np.float32)
    got, _, c, _ = encode(w, q, s, g, False, 3e-9)
    d = w - old
    assert c.push > 0
    assert float(((got - old) * d).sum() / np.square(d).sum()) > 0.97


def test_what_matters_gets_the_bits():
    w, q, s, g = layer(256, 256)
    rows, cols = np.full(256, 0.01), np.full(256, 0.01)
    rows[:32] = cols[:32] = 1
    error = np.square(encode(w, q, s, g, False, 3e-9, rows, cols)[0] - w)
    assert error[:32].mean() < 0.7 * error[32:].mean()
    assert error[:, :32].mean() < 0.7 * error[:, 32:].mean()


def test_errors_of_linked_inputs_cancel_out():
    """Inputs that move together: what one column's rounding did, later columns take back."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 12)) @ rng.normal(size=(12, 128)) + 0.5 * rng.normal(size=(4000, 128))
    links = (x.T @ x).astype(np.float32) / 4000
    w, q, s, g = layer(256, 128)
    cols = np.diag(links).copy()
    out = lambda got: float(np.einsum("ij,jk,ik->", got - w, links, got - w))
    plain, size, *_ = encode(w, q, s, g, False, 1e-7, None, cols)
    better, size2, *_ = encode(w, q, s, g, False, 1e-7, None, cols, links)
    assert out(better) < 0.75 * out(plain)
    assert size2 < 1.1 * size


def test_the_threads_dont_change_the_result(monkeypatch):
    w, q, s, g = layer(512, 256)
    monkeypatch.setattr(Q, "PIECE", 1 << 14)
    links = np.eye(256, dtype=np.float32) + 0.2
    got = []
    for n in (1, 4):
        hw.set_threads(n)
        try:
            got.append(encode(w, q, s, g, False, 1e-7, None, None, links)[0])
        finally:
            hw.set_threads(None)
    assert (got[0] == got[1]).all()


def test_groups_without_a_usable_scale_stay_as_they_are():
    w, q, s, g = layer(64, 64)
    s[0, 0], s[1, 1] = 0, np.float16(6e-8)               # none, too small for 1/16
    s[2], q[2] = -s[2], np.minimum(-q[2], 7)
    with np.errstate(all="raise", under="ignore"):
        got, *_ = encode(w, q, s, g, False, 1e-12)
    assert np.isfinite(got).all() and not got[0, :32].any()
    assert np.abs(got[2:] - w[2:]).max() < 0.002


def test_weights_beyond_the_reach_of_fine_steps():
    """A sixteenth of a step only goes 7.9 steps far: where the fine-tune went further, a
    coarser grid is better, and what is cut off counts."""
    w, q, s, g = layer(256, 256)
    w[::4, 5] = 0.4                                      # about 40 steps
    l = fine.Layer(w, q, s, g)
    l.matters(np.ones(256), np.ones(256))
    c = l.choose(1e-12)
    assert c.grid <= 4
    got = Q.dequant(*fine.apply(q, s, g, False, l.encode(1e-12, c)[0], c.grid), 32)
    assert np.abs(got - w).max() < 0.1 * np.abs(w).max()


def test_weights_that_arent_numbers_are_refused():
    w, q, s, g = layer(64, 64)
    w[3, 3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fine.Layer(w, q, s, g)


GOLDEN = {False: "10f2bb7b40edacf85eb4a87d4d058bea0eb70abb6a424f2b3f55dd25c2488acf",
          True: "9584d174507df1a600ae05552aebd66da2602ada1fdf62e9c157367f00e168a7"}


@pytest.mark.parametrize("eight", [False, True])
def test_golden_vectors(eight):
    """The decoder must give these codes and scales for ever."""
    rng = np.random.default_rng(12345)
    q = rng.integers(-127 if eight else -8, 128 if eight else 8, (16, 128)).astype(np.int8)
    s = (rng.random((16, 4)) * 0.01).astype("<f2")
    j = np.rint(rng.standard_normal((16, 128)) * 4).astype(np.int16)
    j[3, :5] = 200, -255, 128, -128, 90
    streams, meta = fine.pack(j)
    codes, scales = fine.apply(q, s, 32, eight, fine.unpack(streams, meta["wide"], j.shape), 4)
    assert Q.digest_q8g((16, 128), codes, scales) == GOLDEN[eight]
