"""Working through a matrix a few rows at a time: the results are those of doing it in one
go (as deltapack did up to 0.9.0, kept here as the reference), with much less memory."""
import hashlib
import threading
import time
import tracemalloc

import numpy as np
import pytest

import deltapack as dp
from deltapack import hw
from deltapack import methods as M
from deltapack import pack as P
from deltapack import quant as Q
from deltapack import st
from deltapack import streams as Z

from conftest import bf16, save

G = 32


# ---------------------------------------------------------------- the reference

def _raw(w, s, group):
    return np.rint(Q._groups(w, group) / s.astype(np.float32)[..., None])


def ref_search(w32: np.ndarray, group: int) -> np.ndarray:
    g = Q._groups(np.asarray(w32, np.float32), group)
    idx = np.abs(g).argmax(axis=2)
    ext = np.take_along_axis(g, idx[..., None], 2)[..., 0]        # signed extreme
    best_s = best_e = None
    for d in Q.SEARCH_DIVS:
        s = (ext / np.float32(-d)).astype(np.float16)
        s[s == 0] = np.float16(1)
        sf = s.astype(np.float32)[..., None]
        e = np.square(np.clip(np.rint(g / sf), -8, 7) * sf - g).sum(axis=2)
        if best_e is None:
            best_s, best_e = s, e
        else:
            better = e < best_e                                       # ties: earlier d
            best_s = np.where(better, s, best_s)
            best_e = np.where(better, e, best_e)
    return best_s


def ref_quantize(w, group, rule=None):
    if (rule or Q.SCALE_RULE) == "amax7":
        s = (np.abs(Q._groups(w, group)).max(axis=2) / np.float32(7)).astype(np.float16)
        s[s == 0] = np.float16(1)
    else:
        s = ref_search(w, group)
    return np.clip(_raw(w, s, group), -8, 7).astype(np.int8).reshape(w.shape), s


def ref_quantize8(w):
    g = Q._groups(w, G)
    s = (np.abs(g).max(axis=2) / np.float32(127)).astype(np.float16)
    s[s == 0] = np.float16(1)
    return np.clip(np.rint(g / s.astype(np.float32)[..., None]), -127, 127).astype(
        np.int8).reshape(w.shape), s


def ref_plan(sB, f, group, qB):
    g = Q._groups(f, group)
    esc = (np.abs(_raw(f, sB, group)) > Q.ESC_LIMIT).any(axis=2)
    base = np.abs(Q._groups(qB, group)).max(axis=2).astype(np.float32) * np.abs(sB.astype(np.float32))
    own = np.abs(g).max(axis=2)
    ratio = np.divide(own, base, out=np.ones_like(own), where=base > 0)
    if np.median(ratio) < Q.SHRUNK:
        esc |= ratio < np.float32(Q.RESCALE)
    sF = ref_quantize(f, group)[1]

    def err(s):
        s = s.astype(np.float32)[..., None]
        return np.square(np.clip(np.rint(g / s), -8, 7) * s - g).sum(axis=2)

    esc |= err(sF) < np.float32(Q.OWN_ESCAPE) * err(sB)
    return esc, np.where(esc, sF, sB)


def ref_streams(qB, qF, plan, group):
    """The five streams of grid4, uncompressed."""
    esc, smap = plan
    qFg = Q._groups(qF, group)
    dq = (qFg.astype(np.int16) - Q._groups(qB, group)).astype(np.int8)
    dq[esc] = 0
    flat = dq.reshape(-1)
    idx = np.flatnonzero(esc.reshape(-1)).astype("<i4")
    u = (qFg.reshape(-1, group)[idx].reshape(-1).astype(np.int16) + 8).astype(np.uint8)
    u = np.concatenate([u, np.zeros(u.size % 2, np.uint8)])
    return {"mask": np.packbits(flat != 0).tobytes(), "vals": flat[flat != 0].tobytes(),
            "esc_idx": idx.tobytes(), "esc_scale": smap.reshape(-1)[idx].astype("<f2").tobytes(),
            "esc_codes": (u[0::2] | (u[1::2] << 4)).tobytes()}


def ref_grid8(qB, sB, f, step=1, share=False):
    raw, g = _raw(f, sB, G), Q._groups(f, G)
    esc = (np.abs(raw) > Q.GRID8_LIMIT).any(axis=2)
    own = np.abs(g).max(axis=2)
    base = np.abs(Q._groups(qB, G)).max(axis=2).astype(np.float32) * np.abs(sB.astype(np.float32))
    esc |= (base == 0) & (own > 0)
    ratio = np.divide(own, base, out=np.ones_like(own), where=base > 0)
    if np.median(ratio) < Q.SHRUNK:
        esc |= ratio < np.float32(Q.RESCALE)
    gB = Q._groups(qB, G).astype(np.int16)
    if share:
        dq = g / sB.astype(np.float32)[..., None] - gB
        dq[esc] = 0
        dq = (step * Q.shared_steps(dq / step)[0]).astype(np.int16)
        dq = np.clip(gB + dq, -127, 127) - gB
    else:
        dq = np.clip(raw, -127, 127).astype(np.int16) - gB
        if step > 1:
            dq = (step * np.rint(dq / step)).astype(np.int16)
            dq = np.clip(gB + dq, -127, 127) - gB
    dq[esc] = 0
    idx = np.flatnonzero(esc.reshape(-1)).astype("<i4")
    eq, es = ref_quantize8(g.reshape(-1, G)[idx]) if idx.size else (np.zeros((0, G), np.int8),
                                                                   np.zeros(0, "<f2"))
    return {"diff": dq.astype("<i2").tobytes(), "esc_idx": idx.tobytes(),
            "esc_scale": es.astype("<f2").tobytes(), "esc_codes": eq.tobytes()}


def plain(streams):
    return {k: Q.unz(v, 1 << 40) for k, v in streams.items()}


# ---------------------------------------------------------------- the same results

def _pair(kind, shape=(70, 256), seed=0):
    """The base's weights and a fine-tune's, for each way through the encoders."""
    rng = np.random.default_rng(seed)
    b = (rng.standard_normal(shape) * 0.05).astype(np.float32)
    b[7, 32:64] = 0                                   # a group without a scale
    noise = rng.standard_normal(shape).astype(np.float32)
    f = {"small": b + 0.0004 * noise, "retrain": b + 0.004 * noise, "far": b + 0.05 * noise,
         "shrunk": b * 0.8 + 0.001 * noise, "few": np.where(noise > 3, b + 0.01, b)}[kind]
    if kind == "retrain":
        f[11, 5], f[60, 90] = 1.0, -2.0               # beyond the base's grid
    half = lambda x: x.astype(np.float16)
    return half(b), half(f.astype(np.float32))


KINDS = ("small", "retrain", "far", "shrunk", "few")


@pytest.fixture(params=[1, 2000, 1 << 18])
def piece(request, monkeypatch):
    monkeypatch.setattr(Q, "PIECE", request.param)
    return request.param


def _views(x):
    """The same matrix as fp32, and as it is stored."""
    return x.astype(np.float32), st.rows(st.TensorRef("t", "F16", x.shape, x))


@pytest.mark.parametrize("rule", ["search", "amax7"])
def test_base_codes(piece, rule):
    b, _ = _pair("small")
    q, s = ref_quantize(b.astype(np.float32), G, rule)
    for w in _views(b):
        got = Q.quantize(w, G, rule)
        assert np.array_equal(got[0], q) and np.array_equal(got[1], s)
        assert np.array_equal(Q.scales_for(w, G, rule), s)
    q, s = ref_quantize8(b.astype(np.float32))
    for w in _views(b):
        got = Q.quantize8(w)
        assert np.array_equal(got[0], q) and np.array_equal(got[1], s)


@pytest.mark.parametrize("kind", KINDS)
def test_four_bit_changes(piece, kind):
    b, f = _pair(kind)
    b32, f32 = b.astype(np.float32), f.astype(np.float32)
    qB, sB = ref_quantize(b32, G)
    plan = ref_plan(sB, f32, G, qB)
    nearest = np.clip(_raw(f32, plan[1], G), -8, 7).astype(np.int8).reshape(f.shape)
    moved = Q.moved_codes(b32, f32, qB, sB, plan, G)
    if kind in ("retrain", "far", "shrunk"):
        assert plan[0].any()
    for x, y in zip(_views(b), _views(f)):
        got = Q.grid_plan(sB, y, G, qB=qB)
        assert np.array_equal(got[0], plan[0]) and np.array_equal(got[1], plan[1])
        for src, codes in ((None, nearest), (x, nearest if moved is None else moved)):
            streams = Q.grid_encode(qB, sB, y, G, src=src)
            assert plain(streams) == ref_streams(qB, codes, plan, G)
            q, s = Q.grid_apply(qB, sB, streams, G)
            assert np.array_equal(q, codes) and np.array_equal(s, plan[1])
        mine = nearest.copy()                         # codes chosen by a caller stay theirs
        streams = Q.grid_encode(qB, sB, y, G, qF=mine, plan=plan)
        assert plain(streams) == ref_streams(qB, nearest, plan, G)
        assert np.array_equal(mine, nearest)


def test_escapes_without_a_scale_of_their_own_choice(piece):
    """own_escape=0: only groups out of reach escape, and get the scale the rule gives."""
    b, f = _pair("retrain")
    f32 = f.astype(np.float32)
    qB, sB = ref_quantize(b.astype(np.float32), G)
    esc = (np.abs(_raw(f32, sB, G)) > Q.ESC_LIMIT).any(axis=2)
    assert 0 < esc.sum() < esc.size
    got = Q.grid_plan(sB, _views(f)[1], G, rescale=0, own_escape=0)
    assert np.array_equal(got[0], esc)
    assert np.array_equal(got[1], np.where(esc, ref_quantize(f32, G)[1], sB))


@pytest.mark.parametrize("codec", Q.CODECS)
@pytest.mark.parametrize("kind", KINDS)
def test_eight_bit_changes(piece, kind, codec):
    b, f = _pair(kind)
    qB, sB = ref_quantize8(b.astype(np.float32))
    for y in _views(f):
        for step, share in ((1, False), (3, False), (1, True), (2, True)):
            streams = Q.grid8_encode(qB, sB, y, codec=codec, step=step, share=share)
            assert plain(streams) == ref_grid8(qB, sB, f.astype(np.float32), step, share)
        q, s = Q.grid8_apply(qB, sB, Q.grid8_encode(qB, sB, y, codec=codec))
        assert np.array_equal(Q.dequant(q, s, G), Q.dequant(q.copy(), s.copy(), G))


def test_long_eight_bit_changes_are_the_same_file(monkeypatch):
    """Compressed in blocks, which are computed as they are needed."""
    b, f = _pair("retrain", (700, 96))
    qB, sB = ref_quantize8(b.astype(np.float32))
    monkeypatch.setattr(Z, "BLOCK", 10_240)        # blocks end inside a row
    streams = Q.grid8_encode(qB, sB, _views(f)[1])
    ref = ref_grid8(qB, sB, f.astype(np.float32))
    assert streams["diff"] == Q.z(ref["diff"], kind="diff")
    assert plain(streams) == ref


@pytest.mark.parametrize("size", [0, 1, 7, 16, 4001])
def test_nibbles(piece, size):
    q = np.random.default_rng(size).integers(-8, 8, size).astype(np.int8)
    u = np.concatenate([(q + 8).astype(np.uint8), np.zeros(size % 2, np.uint8)])
    b = Q.pack_nibbles(q)
    assert b == (u[0::2] | (u[1::2] << 4)).tobytes()
    back = Q.unpack_nibbles(b, (size,))
    assert back.dtype == np.int8 and np.array_equal(back, q)


@pytest.mark.parametrize("codec", Q.CODECS)
def test_damaged_streams_are_refused(piece, codec):
    b, f = _pair("retrain")
    f32 = f.astype(np.float32)
    qB, sB = ref_quantize(b.astype(np.float32), G)
    good = Q.grid_encode(qB, sB, f32, G, codec=codec)
    raw = plain(good)
    n = len(raw["vals"])
    for key, data in (("vals", raw["vals"][:-1]), ("vals", raw["vals"] + b"\1"),
                      ("vals", b"\x7f" * n), ("mask", raw["mask"][:-1]),
                      ("mask", raw["mask"] + b"\0")):
        with pytest.raises(ValueError):
            Q.grid_apply(qB, sB, {**good, key: Q.z(data, codec)}, G)
    for cut in (good["vals"][:-30], good["vals"][:40]):
        with pytest.raises(ValueError):
            Q.grid_apply(qB, sB, {**good, "vals": cut}, G)
    q8, s8 = ref_quantize8(b.astype(np.float32))
    good = Q.grid8_encode(q8, s8, f32, codec=codec)
    raw = plain(good)
    for data in (raw["diff"][:-2], raw["diff"][:-1], raw["diff"] + b"\0\0",
                 b"\xff\x7f" * f.size):
        with pytest.raises(ValueError):
            Q.grid8_apply(q8, s8, {**good, "diff": Q.z(data, codec)})
    with pytest.raises(ValueError):
        Q.grid8_apply(q8, s8, {**good, "diff": good["diff"][:-30]})


# ---------------------------------------------------------------- low-rank changes

def test_large_low_rank_changes_are_found_in_pieces(monkeypatch):
    rng = np.random.default_rng(0)
    b = (rng.standard_normal((600, 256)) * 0.05).astype(np.float32)
    d = (rng.standard_normal((600, 5)) @ rng.standard_normal((5, 256)) * 0.002).astype(np.float32)
    view = st.Rows(d.shape, lambda p: d[p])
    whole = M.auto_choice(d, M.Options())
    assert whole[0] == "lowrank" and whole[1][0] == 5
    same = M.auto_choice(view, M.Options())           # small: read at once, the same numbers
    assert all(np.array_equal(x, y) for x, y in zip(whole[1][1][:3], same[1][1][:3]))
    monkeypatch.setattr(M, "WHOLE", 1000)
    got = M.auto_choice(view, M.Options())
    assert got[0] == "lowrank" and got[1][0] == 5
    kind, streams, meta = M.encode_auto(view, M.Options(), got[1])
    back = M.decode(kind, streams, d.shape, meta)
    assert np.linalg.norm(back - d) < 0.01 * np.linalg.norm(d)
    full = st.Rows(b.shape, lambda p: b[p])
    assert M.auto_choice(full, M.Options(max_rank=8))[0] == "grid4"


def test_no_low_rank_change_is_seen_early(monkeypatch):
    """A retrain has none: three looks at it are enough to know (there were seven)."""
    monkeypatch.setattr(M, "WHOLE", 1000)
    d = np.random.default_rng(0).standard_normal((800, 400)).astype(np.float32)
    read = []

    def look(p):
        read.append(p.stop - p.start)
        return d[p]
    assert M.auto_choice(st.Rows(d.shape, look), M.Options(max_rank=16)) == ("grid4", (None, None))
    assert sum(read) == 3 * len(d)


@pytest.mark.parametrize("rank", [1, 8, 16])
@pytest.mark.parametrize("over", [1, 100, 384])
def test_a_change_that_is_just_low_rank_enough(rank, over):
    """99.1% in `rank` directions, the rest in one or in all others: still found."""
    rng = np.random.default_rng(rank)
    u, _ = np.linalg.qr(rng.standard_normal((800, 400)))
    v, _ = np.linalg.qr(rng.standard_normal((400, 400)))
    s = np.concatenate([np.full(rank, 0.991 / rank), np.full(over, 0.009 / over)]) ** 0.5
    d = ((u[:, :len(s)] * s) @ v[:len(s)]).astype(np.float32)
    kind, plan = M.auto_choice(d, M.Options(max_rank=16))
    assert kind == "lowrank" and plan[0] == rank


@pytest.mark.parametrize("method", ["lowrank", "sign1"])
def test_every_method_takes_rows(method):
    b, f = _pair("retrain")
    d = f.astype(np.float32) - b.astype(np.float32)
    want = M.encode(method, d, M.Options())
    assert M.encode(method, st.Rows(d.shape, lambda p: d[p]), M.Options()) == want


# ---------------------------------------------------------------- memory

def peak(f):
    """(result, bytes allocated at the most while it ran)"""
    tracemalloc.start()
    try:
        r = f()
        return r, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


BIG = (4096, 1024)                                    # 4M weights
N = BIG[0] * BIG[1]


@pytest.fixture
def one_core(monkeypatch):
    """What each core needs at a time is not what is measured here."""
    monkeypatch.setattr(hw, "threads", lambda: 1)
    monkeypatch.setattr(Q, "PIECE", 1 << 14)
    monkeypatch.setattr(Z, "BLOCK", 1 << 18)
    monkeypatch.setattr(M, "WHOLE", 1 << 14)
    monkeypatch.setattr(st.Writer, "CHUNK", 1 << 18)


def test_memory_of_the_encoders(one_core):
    b, f = _pair("retrain", BIG)
    x, y = _views(b)[1], _views(f)[1]
    (q, s), used = peak(lambda: Q.quantize(x, G))
    assert used < 1.5 * N                             # the codes; it was 12
    (q8, s8), used = peak(lambda: Q.quantize8(x))
    assert used < 1.5 * N
    d = st.Rows(BIG, lambda p: y[p] - x[p])
    _, used = peak(lambda: M.auto_choice(d, M.Options(max_rank=8)))
    assert used < 1.5 * N                             # it was 18
    streams, used = peak(lambda: Q.grid_encode(q, s, y, G, src=x, codec="zlib"))
    assert used < 2.5 * N                             # it was 24
    _, used = peak(lambda: Q.grid_apply(q, s, streams, G))
    assert used < 1.8 * N
    streams, used = peak(lambda: Q.grid8_encode(q8, s8, y, codec="zlib"))
    assert used < 3.5 * N                             # it was 17
    _, used = peak(lambda: Q.grid8_apply(q8, s8, streams))
    assert used < 2.5 * N                             # half of it has codes of its own


def _folder(path, w, head=None):
    path.mkdir()
    t = {"model.layers.0.mlp.up_proj.weight": w}
    if head is not None:
        t["lm_head.weight"] = head
    st.write(str(path / "model.safetensors"), t)
    (path / "config.json").write_text('{"architectures": ["LlamaForCausalLM"]}')
    return str(path)


@pytest.mark.parametrize("name", ["mlp", "head"])
@pytest.mark.parametrize("kind", ["retrain", "same"])
def test_memory_of_a_delta(tmp_path, one_core, name, kind):
    """From the files to the delta pack, everything included."""
    b, f = _pair("retrain", BIG)
    f = b if kind == "same" else f
    small = np.zeros((1, 32), np.float16)
    one = (lambda w: (w, None)) if name == "mlp" else (lambda w: (small, w))
    B, F = _folder(tmp_path / "b", *one(b)), _folder(tmp_path / "f", *one(f))
    base, out = str(tmp_path / "b.mbp"), str(tmp_path / "f.mdp")
    _, used = peak(lambda: P.pack_base(B, base))
    assert used < 3 * N
    opt = M.Options(codec="zlib", max_rank=8)
    meta, used = peak(lambda: P.pack_delta(base, F, out, method="auto", base_weights=B, opt=opt))
    assert used < (0.5 if kind == "same" else 4.5) * N
    assert (tmp_path / "f.mdp").stat().st_size > (0 if kind == "same" else 0.1 * N)


def test_a_tensor_is_let_go_before_the_next(tmp_path, one_core):
    """Two equal tensors take no more memory than one."""
    b, f = _pair("retrain", (2048, 1024))
    used = []
    for k in (1, 3):
        for d, w in (("b", b), ("f", f)):
            (tmp_path / f"{d}{k}").mkdir()
            st.write(str(tmp_path / f"{d}{k}" / "model.safetensors"),
                     {f"layers.{i}.weight": w for i in range(k)})
        B, F, base = (str(tmp_path / f"{x}{k}") for x in ("b", "f", "p"))
        P.pack_base(B, base)
        used.append(peak(lambda: P.pack_delta(base, F, str(tmp_path / f"d{k}"), method="auto",
                                              base_weights=B,
                                              opt=M.Options(codec="zlib", max_rank=8)))[1])
    assert used[1] < used[0] + 0.3 * b.size


# ---------------------------------------------------------------- whole packs

def test_rows_convert_what_is_asked_for():
    x = np.random.default_rng(0).standard_normal((6, 4, 2)).astype(np.float32)
    for t in (st.TensorRef("t", "F32", x.shape, x), st.TensorRef("t", "F16", x.shape, x.astype("<f2")),
              st.from_bytes("t", *bf16(x))):
        r, whole = st.rows(t), st.to_f32(t).reshape(6, 8)
        assert r.shape == (6, 8) and len(r) == 6 and r.size == 48
        assert r[2:4].dtype == np.float32 and np.array_equal(r[2:4], whole[2:4])
        assert np.array_equal(np.asarray(r), whole)
    with pytest.raises(TypeError):
        st.rows(st.TensorRef("t", "I64", (2, 2), np.zeros((2, 2), np.int64)))


def test_signed_zeros_and_nans_count_as_bytes(tmp_path):
    """`same` means the same bytes, not equal numbers."""
    b, _ = _pair("small", (64, 64))
    b[0, 0] = 0.0
    f = b.copy()
    f[0, 0] = -0.0
    nan = b.copy()
    nan[0, 1] = np.nan
    same = lambda x, y: st.same_bytes(st.TensorRef("t", "F16", x.shape, x),
                                      st.TensorRef("t", "F16", y.shape, y))
    assert same(b, b.copy()) and same(nan, nan.copy()) and not same(b, f)
    assert not same(b, b.reshape(32, 128))


def test_the_whole_pack_is_as_before(tmp_path, monkeypatch):
    """One piece or many: byte for byte the same files."""
    rng = np.random.default_rng(3)
    b, f = _pair("retrain", (300, 256))
    low = (b + (rng.standard_normal((300, 2)) @ rng.standard_normal((2, 256)) * 0.002)
           ).astype(np.float16)
    B = _folder(tmp_path / "b", b, b)
    out = []
    for size in (1 << 30, 3000):
        monkeypatch.setattr(Q, "PIECE", size)
        base = str(tmp_path / f"{size}.mbp")
        P.pack_base(B, base)
        files = [base]
        for i, w in enumerate((f, low)):
            if size == 3000:
                F = str(tmp_path / f"f{i}")
            else:
                F = _folder(tmp_path / f"f{i}", w, w)
            files.append(str(tmp_path / f"{size}-{i}.mdp"))
            P.pack_delta(base, F, files[-1], method="auto", base_weights=B)
        out.append([(sf.metadata["tensors"], {n: sf.get_bytes(n) for n in sf.names()})
                    for sf in map(st.SafeFile, files)])
    assert out[0] == out[1]
    assert dp.open(str(tmp_path / "3000.mbp"), str(tmp_path / "3000-1.mdp"), quiet=True)


# ---------------------------------------------------------------- several cores

def test_each_waits_for_all_and_reports_what_went_wrong(monkeypatch):
    monkeypatch.setattr(hw, "threads", lambda: 4)
    assert Q.each(lambda x: x * x, list(range(50))) == [x * x for x in range(50)]
    # inside a part, everything is done by the core that has it: no waiting for each other
    assert Q.each(lambda x: sum(Q.each(lambda y: x * y, [1, 2, 3])), list(range(20))) == [
        6 * x for x in range(20)]
    running, done = [], []

    def work(x):
        running.append(x)
        if x == 1:
            raise RuntimeError("no")
        time.sleep(0.02)
        done.append(x)

    with pytest.raises(RuntimeError, match="no"):
        Q.each(work, list(range(200)))
    assert len(done) == len(running) - 1 < 150        # the rest was called off
    before = len(running)
    time.sleep(0.05)
    assert len(running) == before


def test_threads_are_started_once(monkeypatch):
    """Three in the pool, of which two help the thread that asks."""
    monkeypatch.setattr(hw, "threads", lambda: 3)
    names, now, most, lock = set(), [0], [0], threading.Lock()

    def part(_):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        names.add(threading.current_thread().name)
        time.sleep(0.0005)
        with lock:
            now[0] -= 1
    for _ in range(30):
        Q.each(part, list(range(12)))
    here = threading.current_thread().name
    assert here in names and len(names - {here}) <= 3 and 1 < most[0] <= 3


def test_an_empty_stream_is_not_compressed(monkeypatch):
    want = Z.lzma.compress(b"", format=Z.lzma.FORMAT_XZ, check=Z.lzma.CHECK_NONE)
    monkeypatch.setattr(Z.lzma, "compress", None)
    assert Q.z(b"") == want and Q.unz(want, 0) == b""


def test_hashing_makes_no_copy():
    q, s = np.ones((2048, 512), np.int8), np.ones((2048, 16), np.float16)
    want = hashlib.sha256(b"q8g\0" + repr(((2048, 512), 32)).encode() + q.tobytes()
                          + s.tobytes()).hexdigest()
    got, used = peak(lambda: Q.digest_q8g((2048, 512), q, s))
    assert got == want and used < 0.1 * q.size
    assert Q.digest_q8g((512, 2048), np.asfortranarray(q.T), np.ones((512, 64), np.float16)) == \
        Q.digest_q8g((512, 2048), q.reshape(512, 2048), np.ones((512, 64), np.float16))


def test_an_8_bit_tensor_of_a_pack_is_not_copied(tmp_path):
    w = np.random.default_rng(0).normal(0, .01, (4096, 256)).astype(np.float32)
    save(str(tmp_path / "m.safetensors"), {"lm_head.weight": w})
    P.pack_base(str(tmp_path / "m.safetensors"), str(tmp_path / "b.mbp"), group=G)
    pack = P.Pack(str(tmp_path / "b.mbp"))
    assert pack.tensors["lm_head.weight"]["kind"] == "q8g"
    (q, s), used = peak(lambda: pack.q8g("lm_head.weight"))
    want = Q.quantize8(st.rows(st.SafeFile(str(tmp_path / "m.safetensors")).get("lm_head.weight")))
    assert np.array_equal(q, want[0]) and np.array_equal(s, want[1]) and used < 0.1 * w.size
