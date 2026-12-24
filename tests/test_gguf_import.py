"""GGUF files as fine-tunes and as safetensors folders: llama.cpp's own converter
writes them here, and what comes back is compared with the weights they were made from.

Needs what test_gguf.py needs (llama.cpp's converter, a tokenizer, torch)."""
import json
import os
import shutil
import struct
import subprocess
import sys
import types

import numpy as np
import pytest

import deltapack as dp
from deltapack import cli, st
from deltapack import gguf_export as G
from deltapack import gguf_import as I
from deltapack import hw
from deltapack import methods as M
from deltapack import quant as Q

from test_gguf import ARCHS, _tiny_model, gguf  # noqa: F401  (gguf is a fixture)

# where the scales are in a block that gguf-py can read but not write
SCALES = {"Q2_K": (84, (80, 82, 84)), "Q3_K": (110, (108, 110)), "Q4_K": (144, (0, 2, 4)),
          "Q5_K": (176, (0, 2, 4)), "IQ4_XS": (136, (0, 2))}
WRITTEN = ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1")


def _random_blocks(kind, rng, rows=24, supers=3):
    """Random valid bytes [rows, supers blocks of 256 weights] of a K-quant."""
    size, at = SCALES[kind]
    raw = rng.integers(0, 256, (rows * supers, size), dtype=np.uint8)
    for a, b in zip(at, at[1:]):
        raw[:, a:b] = (rng.uniform(1e-4, 4e-4, (len(raw), 1)).astype("<f2")).view(np.uint8)
    return raw.reshape(rows, supers * size)


@pytest.mark.parametrize("kind", [*WRITTEN, "Q6_K"])
def test_unchanged_weights_are_recognized(gguf, kind):
    """The base's weights round to the very codes in the file, for a file that was
    quantized from the same weights, although it keeps its scales in 16 bits."""
    rng = np.random.default_rng(1)
    w = (rng.standard_normal((256, 512)) * 0.03).astype(np.float32)
    w[3, 100] = 0.6
    t = gguf.GGMLQuantizationType[kind]
    raw = G.q6_k_quantize(w) if kind == "Q6_K" else gguf.quants.quantize(w, t)
    assert not I.Grid(gguf, raw, t, w.shape).moved(w).any()


@pytest.mark.parametrize("kind", [*WRITTEN, *SCALES])
def test_moved_weights_are_found(gguf, kind):
    rng = np.random.default_rng(2)
    t = gguf.GGMLQuantizationType[kind]
    if kind in SCALES:
        raw = _random_blocks(kind, rng)
        shape = (24, 768)
    else:
        shape = (24, 768)
        raw = gguf.quants.quantize((rng.standard_normal(shape) * 0.03).astype(np.float32), t)
    g = I.Grid(gguf, raw, t, shape)
    v = gguf.quants.dequantize(raw, t).reshape(shape)
    assert np.array_equal(g.values(), v)
    assert not g.moved(v).any()
    # a weight that is one code away in the base: the file moved it by one step
    x = v.copy()
    step = np.sort(np.unique(np.abs(v[0, :32] - v[0, 0])))[1]
    inside = np.argsort(v[0, :32])[len(v[0, :32]) // 2]
    x[0, inside] = v[0, inside] + step
    d = g.moved(x)
    assert np.count_nonzero(d) <= 1
    if d.any():
        assert d[0, inside] == pytest.approx(v[0, inside] - x[0, inside], rel=0.6)
    far = v + 100 * np.abs(v).max()
    assert (g.moved(far)[:, :] <= 0).all()


def _quantized(gguf, w, kind):
    t = gguf.GGMLQuantizationType[kind]
    return I.Grid(gguf, gguf.quants.quantize(w, t), t, w.shape)


@pytest.mark.parametrize("kind, limit", [("Q8_0", 0.06), ("Q4_0", 0.12)])
def test_low_rank_change_comes_out_of_the_rounding(gguf, kind, limit):
    rng = np.random.default_rng(3)
    w = (rng.standard_normal((768, 1024)) * 0.03).astype(np.float32)
    x = (rng.standard_normal((768, 2)) @ rng.standard_normal((2, 1024)) * 0.003).astype(np.float32)
    g = _quantized(gguf, w + x, kind)
    err = lambda d: np.linalg.norm(d - x) / np.linalg.norm(x)
    got = I.estimate(g, w) - w
    assert err(got) < limit
    assert err(got) < err(g.values() - w) / 3
    assert np.linalg.matrix_rank(got, tol=1e-3 * np.linalg.norm(got)) == 2


def test_other_changes_are_kept(gguf):
    """A change that isn't low-rank must not be taken for rounding noise."""
    rng = np.random.default_rng(4)
    w = (rng.standard_normal((512, 512)) * 0.03).astype(np.float32)
    x = (rng.standard_normal((512, 512)) * 0.01).astype(np.float32)
    got = I.estimate(_quantized(gguf, w + x, "Q8_0"), w) - w
    assert np.linalg.norm(got - x) / np.linalg.norm(x) < 0.1
    # a low-rank part does not hide the rest
    x += (rng.standard_normal((512, 1)) @ rng.standard_normal((1, 512)) * 0.02).astype(np.float32)
    got = I.estimate(_quantized(gguf, w + x, "Q8_0"), w) - w
    assert np.linalg.norm(got - x) / np.linalg.norm(x) < 0.1


def test_a_small_change_of_higher_rank_comes_out_too(gguf):
    """A LoRA whose weaker directions are under the noise at first sight."""
    rng = np.random.default_rng(5)
    w = (rng.standard_normal((768, 1024)) * 0.03).astype(np.float32)
    u, v = (np.linalg.qr(rng.standard_normal((n, 12)))[0] for n in w.shape)
    x = ((u * np.geomspace(0.05, 0.01, 12)) @ v.T).astype(np.float32)
    g = _quantized(gguf, w + x, "Q8_0")
    got = I.estimate(g, w) - w
    err = np.linalg.norm(got - x) / np.linalg.norm(x)
    assert err < 0.5 < 1.4 < np.linalg.norm(g.values() - w - x) / np.linalg.norm(x)


def test_a_whole_model_gets_the_less_noisy_values(gguf):
    """Next to a change larger than the rounding, the file's own values are closer; next to
    a smaller one, the base's are. A delta always starts from the base's."""
    rng = np.random.default_rng(6)
    w = (rng.standard_normal((512, 512)) * 0.03).astype(np.float32)
    for size, file_wins in ((0.01, True), (0.0002, False)):
        x = (rng.standard_normal((512, 512)) * size).astype(np.float32)
        g = _quantized(gguf, w + x, "Q4_0")
        err = lambda y: np.linalg.norm(y - w - x)
        whole, delta = I.estimate(g, w, whole=True), I.estimate(g, w)
        assert np.array_equal(whole, g.values()) == file_wins
        assert (err(g.values()) < err(delta)) == file_wins
        assert err(whole) == min(err(g.values()), err(delta))
        assert np.mean(delta == w) > (0.3 if file_wins else 0.95)


def test_iq4_weights_on_the_border_of_two_codes(gguf):
    """The 16-bit scale is off by a little of the weight itself, not of the nearest code."""
    t = gguf.GGMLQuantizationType.IQ4_NL
    # code 8 is 1 step, and the next one 13: the border is 7. 7.002 may be either.
    scale = np.array([0.001], np.float16)
    raw = np.concatenate([scale.view(np.uint8), np.full(16, 0x88, np.uint8)])[None]
    g = I.Grid(gguf, raw, t, (1, 32))
    w = np.full((1, 32), 7.002 * float(scale[0]), np.float32)
    assert not g.moved(w).any()
    assert g.moved(w * 1.01).all()


def ref_estimate(g, w, opt=None, whole=False):
    """I.estimate as it was up to 0.9.0: with every matrix in memory at once."""
    opt = opt or M.Options()
    size = lambda x: float(np.abs(x).sum(dtype=np.float64))
    noisier = lambda a, b: np.vdot(a, a) > np.vdot(b, b)
    v, d = g.values(), g.moved(w)
    if not d.any():
        return w
    rng = np.random.default_rng(opt.seed)
    most = min(opt.max_rank, min(w.shape) // 4)
    off = v - w
    noise = off - d
    first = np.vdot(noise, noise) < np.vdot(d, d)
    total, best, left, r = size(d), None, 1.0, d
    for i in range(I.ROUNDS):
        if first and i == 0:
            y, z = off, noise
        else:
            y = r if best is None else best + r
            z = r * rng.choice(np.array([-1, 1], np.float32), r.shape)
        top = M.top_singular(z, 1, opt.seed)[1][0]
        u, s, vt = M.top_singular(y, most + 1, opt.seed)
        k = int((s > 1.1 * top).sum())
        if not 1 <= k <= most:
            break
        new = (u[:, :k] * s[:k]) @ vt[:k]
        r_new = g.moved(w + new)
        now = size(r_new) / total
        if now >= left:
            break
        done = now > 0.8 * left or now < 0.02
        best, r, left = new, r_new, now
        if done:
            break
    if best is None:
        return v if whole and noisier(d, v - w - d) else w + d
    left = min(left, size(g.moved(I._bf16(w + best))) / size(d))
    if left <= 1 - I.EXPLAINED:
        return w + best
    if whole and noisier(r, v - w - d):
        return v
    return w + best + r


CHANGES = {"none": (0, 0, 0), "low-rank": (0.003, 2, 0), "many ranks": (0.0006, 12, 0),
           "retrain": (0, 0, 0.004), "small": (0, 0, 0.0002), "both": (0.003, 2, 0.002)}


def _change(name, shape, rng):
    low, rank, noise = CHANGES[name]
    x = rng.standard_normal(shape) * noise
    if rank:
        x = x + rng.standard_normal((shape[0], rank)) @ rng.standard_normal((rank, shape[1])) * low
    return x.astype(np.float32)


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("name", CHANGES)
@pytest.mark.parametrize("kind", ["Q8_0", "Q4_0"])
def test_working_in_pieces_changes_nothing(gguf, kind, name, whole, monkeypatch):
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((400, 512)) * 0.03).astype(np.float32)
    want = ref_estimate(_quantized(gguf, w + _change(name, w.shape, rng), kind), w, whole=whole)
    rng = np.random.default_rng(7)
    rng.standard_normal((400, 512))
    for chunk, keep in ((1 << 20, 1 << 26), (5000, 0), (5000, 1 << 26)):
        monkeypatch.setattr(I, "CHUNK", chunk)
        monkeypatch.setattr(I, "KEEP", keep)
        g = _quantized(gguf, w + _change(name, w.shape, np.random.default_rng(1)), kind)
        want = ref_estimate(g, w, whole=whole)
        got = I.estimate(g, w, whole=whole)
        assert np.abs(got - want).max() <= 1e-7      # the last bit of a matrix product
        assert np.array_equal(got == w, want == w)
        view = I.changes(g, st.Rows(w.shape, lambda p: w[p]), whole=whole)
        assert (view is None) == (name == "none")
        if view is not None:
            assert np.abs(np.concatenate([view[p] for p in g.parts]) - want).max() <= 1e-7


@pytest.mark.parametrize("name, limit", [("none", 0.7), ("low-rank", 4.8), ("retrain", 4.8)])
def test_memory_of_reading_a_tensor(gguf, name, limit, monkeypatch):
    """One working copy in fp32 (4 bytes a weight); it was up to 35 bytes a weight."""
    from test_pieces import peak
    monkeypatch.setattr(hw, "threads", lambda: 1)
    monkeypatch.setattr(I, "CHUNK", 1 << 14)
    monkeypatch.setattr(I, "KEEP", 1 << 16)
    rng = np.random.default_rng(8)
    w = (rng.standard_normal((4096, 1024)) * 0.03).astype(np.float32)
    t = gguf.GGMLQuantizationType.Q8_0
    raw = gguf.quants.quantize(w + _change(name, w.shape, rng), t)
    g = I.Grid(gguf, raw, t, w.shape)
    base = st.rows(st.TensorRef("t", "F32", w.shape, w))
    out = np.empty(w.shape, np.float16)

    def read():
        r = I.changes(g, base, M.Options(max_rank=8))
        for p in g.parts if r is not None else ():
            out[p] = r[p]

        return r is not None

    found, used = peak(read)
    assert found == (name != "none")
    assert used < limit * w.size


# ---------------------------------------------------------------- whole models

def _convert(folder, out, outtype="q8_0", *extra):
    r = subprocess.run([sys.executable, os.path.join(G.llama_cpp_dir(), "convert_hf_to_gguf.py"),
                        str(folder), "--outtype", outtype, "--outfile", str(out), *extra],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return str(out)


def _copy(src, dst, tensors=None, **config):
    shutil.copytree(src, dst)
    if tensors is not None:
        st.write(os.path.join(dst, "model.safetensors"),
                 {k: np.asarray(v, np.float32) for k, v in tensors.items()})
    if config:
        _json(dst, "config.json", **config)
    return str(dst)


def _json(folder, name, **changes):
    path = os.path.join(folder, name)
    d = json.load(open(path)) if os.path.exists(path) else {}
    d.update(changes)
    with open(path, "w") as f:
        json.dump(d, f)


def _kinds(view):
    return {n: t["kind"] for n, t in view.dtensors.items() if t["kind"] != "same"}


def _pair(tmp_path, arch):
    """(base folder, fine-tune folder, fine-tune weights, names of what changed)"""
    rng = np.random.default_rng(1)
    w = _tiny_model(str(tmp_path / "Base"), arch, rng)
    ft = dict(w)
    first = "qkv_proj" if ARCHS[arch].get("fused") else "q_proj"
    names = [f"model.layers.0.self_attn.{first}.weight", "model.layers.1.mlp.down_proj.weight"]
    for n in names:
        a, b = w[n].shape
        ft[n] = w[n] + 0.02 * rng.standard_normal((a, 1)) @ rng.standard_normal((1, b))
    return (str(tmp_path / "Base"), _copy(tmp_path / "Base", tmp_path / "FT", ft), ft, names)


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_delta_from_gguf_matches_the_fine_tune(tmp_path, gguf, arch, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    base, folder, ft, names = _pair(tmp_path, arch)
    f = _convert(folder, tmp_path / "FT.Q8_0.gguf")
    b = dp.base(base, "b.mbp", quiet=True)
    d = dp.make(b, f, base_weights=base, quiet=True)
    assert d == "FT.Q8_0.mdp"
    v = dp.open(b, d)
    assert _kinds(v) == dict.fromkeys(names, "lowrank")       # and nothing else
    w = st.open_model(base)
    b4 = dp.open(b)
    for n in names:
        x = ft[n] - st.to_f32(w[n].get(n))
        got = v.tensor_f32(n).reshape(x.shape) - b4.tensor_f32(n).reshape(x.shape)
        assert np.linalg.norm(got - x) / np.linalg.norm(x) < 0.12, n
    assert v.files.keys() == b4.files.keys()
    assert all(v.file_bytes(n) == b4.file_bytes(n) for n in v.files)


def test_folder_from_gguf_with_its_base(tmp_path, gguf, monkeypatch, capsys):
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    base, folder, ft, names = _pair(tmp_path, "llama")
    f = _convert(folder, tmp_path / "FT.Q8_0.gguf")
    assert cli.main(["from-gguf", f, "-o", "out", "--base", base]) == 0
    got, w = st.open_model("out"), st.open_model(base)
    assert set(got) == set(w)
    for n in w:
        same = got[n].get_bytes(n) == w[n].get_bytes(n)
        assert same == (n not in names), n
    for n in names:
        x = ft[n] - st.to_f32(w[n].get(n))
        assert np.linalg.norm(st.to_f32(got[n].get(n)) - ft[n]) / np.linalg.norm(x) < 0.12
    assert (tmp_path / "out" / "config.json").read_bytes() == \
        (tmp_path / "Base" / "config.json").read_bytes()
    # the folder gives the same delta as the file does
    b = dp.base(base, "b.mbp", quiet=True)
    one, two = (dp.open(b, dp.make(b, x, o, base_weights=base, quiet=True))
                for x, o in ((f, "a.mdp"), ("out", "c.mdp")))
    assert one.root == two.root


@pytest.mark.parametrize("arch", ["llama", "qwen2", "gemma3", "mistral", "phi3"])
def test_folder_from_gguf_alone(tmp_path, gguf, arch, monkeypatch):
    """No base: settings and tokenizer come out of the file too, and it runs."""
    torch = pytest.importorskip("torch")
    import transformers
    monkeypatch.chdir(tmp_path)
    _, folder, _, _ = _pair(tmp_path, arch)
    _json(folder, "config.json", pad_token_id=0)
    out = dp.from_gguf(_convert(folder, tmp_path / "Alone.gguf"), quiet=True)
    assert out == "Alone"
    x = torch.tensor([[5, 77, 1234, 9, 20000, 31]])
    logits = []
    for p in (folder, out):
        m = transformers.AutoModelForCausalLM.from_pretrained(p, dtype=torch.float32).eval()
        with torch.no_grad():
            logits.append(m(x).logits[0].double())
    n = min(a.shape[-1] for a in logits)             # llama.cpp drops Gemma 3's unused rows
    logits = [a[:, :n].log_softmax(-1) for a in logits]
    kl = float((logits[0].exp() * (logits[0] - logits[1])).sum(-1).mean())
    assert kl < 1e-3
    kept = [json.load(open(os.path.join(p, "config.json")))["architectures"] for p in (folder, out)]
    if arch == "mistral":                            # a GGUF file calls these "llama"
        kept[0] = ["LlamaForCausalLM"]
    assert kept[0] == kept[1]
    if arch == "gemma3":                             # this toy has Qwen's tokenizer
        return
    tok = [transformers.AutoTokenizer.from_pretrained(p) for p in (folder, out)]
    s = "Hello world, 12 cats — größer!"
    assert tok[0].encode(s) == tok[1].encode(s)


def test_split_files(tmp_path, gguf, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    base, folder, _, names = _pair(tmp_path, "qwen2")
    _convert(folder, tmp_path / "FT.gguf", "q8_0", "--split-max-tensors", "9")
    parts = sorted(p.name for p in tmp_path.glob("FT-0*.gguf"))
    assert len(parts) > 2
    b = dp.base(base, "b.mbp", quiet=True)
    d = dp.make(b, parts[0], base_weights=base, quiet=True)
    assert d == "FT.mdp"
    assert _kinds(dp.open(b, d)) == dict.fromkeys(names, "lowrank")
    os.remove(parts[1])
    with pytest.raises(ValueError, match="parts"):
        dp.make(b, parts[0], base_weights=base, quiet=True)


@pytest.mark.parametrize("arch, outtype", [("qwen2", "q8_0"), ("gemma3", "f16"), ("llama", "bf16"),
                                           ("phi3", "f32")])
def test_the_header_reads_as_with_the_gguf_package(tmp_path, gguf, arch, outtype, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    _tiny_model("m", arch, np.random.default_rng(0))
    _convert("m", "m.gguf", outtype)
    ref, r = gguf.GGUFReader("m.gguf"), I.Reader("m.gguf")
    for k, f in ref.fields.items():
        if not k.startswith("GGUF.") and k not in I.UNUSED:
            assert r.get(k) == f.contents(), k
    assert list(r.tensors) == [t.name for t in ref.tensors]
    for t in ref.tensors:
        g = r.grid(t.name)
        assert r.shape(t.name) == tuple(int(x) for x in reversed(t.shape))
        assert r.tensors[t.name].tensor_type == t.tensor_type
        assert np.array_equal(g.values().reshape(-1),
                              gguf.quants.dequantize(t.data, t.tensor_type).reshape(-1))


def test_every_kind_of_value_in_a_header(tmp_path, gguf):
    w = gguf.GGUFWriter(str(tmp_path / "v.gguf"), "llama")
    values = {"a.u8": 200, "b.i8": -3, "c.u16": 60000, "d.i16": -300, "e.u32": 4 * 10**9,
              "f.i32": -5, "g.f32": 0.5, "h.bool": True, "i.u64": 2**63, "j.i64": -(2**60),
              "k.f64": 0.1, "l.string": "h\u00e9 \u2581", "m.array": [1, -2, 3],
              "n.array": ["a", "", "\u00df"], "o.array": [0.5, 0.25], "p.array": [True, False]}
    for (k, v), add in zip(values.items(), (
            w.add_uint8, w.add_int8, w.add_uint16, w.add_int16, w.add_uint32, w.add_int32,
            w.add_float32, w.add_bool, w.add_uint64, w.add_int64, w.add_float64, w.add_string,
            *[w.add_array] * 4)):
        add(k, v)
    w.add_custom_alignment(64)
    w.add_tensor("x", np.arange(6, dtype=np.float32).reshape(2, 3))
    w.add_tensor("y", np.arange(4, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    r = I.Reader(str(tmp_path / "v.gguf"))
    assert {k: r.get(k) for k in values} == values
    assert r.shape("x") == (2, 3) and r.grid("x").values().tolist() == [[0, 1, 2], [3, 4, 5]]
    assert r.grid("y").values().tolist() == [[0, 1, 2, 3]]


def test_any_cut_of_a_file_is_refused(tmp_path, gguf):
    path = str(tmp_path / "v.gguf")
    w = gguf.GGUFWriter(path, "llama")
    w.add_array("tokenizer.ggml.tokens", ["a", "bc"])
    w.add_tensor("x", np.zeros((2, 32), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with open(path, "rb") as f:
        whole = f.read()
    end = max(i for i in range(len(whole)) if whole[i]) + 1
    I.Reader(path)
    for n in [*range(4, end), len(whole) - 64]:
        with open(path, "wb") as f:
            f.write(whole[:n])
        with pytest.raises(ValueError, match="damaged or incomplete"):
            I.Reader(path)
    for at, bad in ((4, b"\x00\x00\x00\x03"), (8, b"\xff" * 8), (16, b"\xff" * 8)):
        with open(path, "wb") as f:                   # a big-endian file; absurd counts
            f.write(whole[:at] + bad + whole[at + len(bad):])
        with pytest.raises(ValueError):
            I.Reader(path)


def test_arrays_nested_too_deep_are_refused(tmp_path):
    path = str(tmp_path / "v.gguf")
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1) + b"a"
                + struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 50_000)
    with pytest.raises(ValueError, match="damaged or incomplete"):
        I.Reader(path)


def test_memory_of_a_large_vocabulary(tmp_path, gguf):
    from test_pieces import peak
    path, n = str(tmp_path / "v.gguf"), 20_000
    w = gguf.GGUFWriter(path, "llama")
    w.add_array("tokenizer.ggml.tokens", [f"word{i}" for i in range(n)])
    w.add_array("tokenizer.ggml.merges", [f"word{i} x" for i in range(n)])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    r, used = peak(lambda: I.Reader(path))
    assert r.get("tokenizer.ggml.tokens")[-1] == f"word{n - 1}"
    assert used < 200 * n                             # it was 1700 a word


def _pad_shapes(gguf, path):
    """Store every shape with four dimensions, as llama.cpp does since December 2026."""
    r = gguf.GGUFReader(path)
    at, data = min(int(t.field.offset) for t in r.tensors), int(r.data_offset)
    with open(path, "rb") as f:
        b = f.read()
    out = bytearray(b[:at])
    for _ in r.tensors:
        k = 8 + struct.unpack_from("<Q", b, at)[0]
        n = struct.unpack_from("<I", b, at + k)[0]
        dims = struct.unpack_from(f"<{n}Q", b, at + k + 4)
        out += b[at:at + k] + struct.pack("<I4Q", 4, *dims, *[1] * (4 - n))
        out += b[at + k + 4 + 8 * n:at + k + 16 + 8 * n]      # its type and place
        at += k + 16 + 8 * n
    out += bytes(-len(out) % r.alignment) + b[data:]
    with open(path, "wb") as f:
        f.write(out)
    assert all(len(t.shape) == 4 for t in I.Reader(path).tensors.values())


@pytest.mark.parametrize("arch, outtype", [("llama", "q8_0"), ("gemma3", "q8_0"), ("qwen2", "f16")])
def test_shapes_with_four_dimensions(tmp_path, gguf, arch, outtype, monkeypatch):
    """The same model either way: as a delta, as a folder with its base, and by itself."""
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    base, ft, *_ = _pair(tmp_path, arch)
    _convert(ft, "a.gguf", outtype)
    shutil.copy("a.gguf", "b.gguf")
    _pad_shapes(gguf, "b.gguf")
    dp.base(str(base), "base.mbp", quiet=True)
    roots = []
    for x in "ab":
        dp.make("base.mbp", f"{x}.gguf", f"{x}.mdp", base_weights=str(base), quiet=True)
        roots.append(st.SafeFile(f"{x}.mdp").metadata["root_sha256_out"])
        dp.from_gguf(f"{x}.gguf", f"{x}-based", base=str(base), quiet=True)
        dp.from_gguf(f"{x}.gguf", f"{x}-alone", quiet=True)
    assert roots[0] == roots[1]
    for how in ("based", "alone"):
        a, b = st_read(f"a-{how}"), st_read(f"b-{how}")
        assert a.keys() == b.keys() and all(np.array_equal(a[n], b[n]) for n in a)


@pytest.mark.parametrize("outtype", ["f16", "bf16", "f32"])
def test_uncompressed_files(tmp_path, gguf, outtype, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    base, folder, _, names = _pair(tmp_path, "llama")
    f = _convert(folder, tmp_path / "FT.gguf", outtype)
    b = dp.base(base, "b.mbp", quiet=True)
    v = dp.open(b, dp.make(b, f, base_weights=base, quiet=True))
    assert _kinds(v) == dict.fromkeys(names, "lowrank")


def test_tied_output_layer(tmp_path, gguf, monkeypatch):
    """Some GGUF files of tied models store the output layer again; that isn't a change."""
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    base, _, ft, names = _pair(tmp_path, "llama")
    b = dp.base(base, "b.mbp", quiet=True)
    emb = ft["model.embed_tokens.weight"]
    twice = _copy(base, tmp_path / "Twice", {**ft, "lm_head.weight": emb},
                  tie_word_embeddings=False)
    f = _convert(twice, tmp_path / "Twice.gguf")
    assert "output.weight" in {t.name for t in gguf.GGUFReader(f).tensors}
    v = dp.open(b, dp.make(b, f, base_weights=base, quiet=True))
    assert _kinds(v) == dict.fromkeys(names, "lowrank")
    # a different output layer is one: it is kept, and the model says so
    own = np.random.default_rng(7).standard_normal(emb.shape) * 0.02
    untied = _copy(base, tmp_path / "Own", {**ft, "lm_head.weight": own},
                   tie_word_embeddings=False)
    v = dp.open(b, dp.make(b, _convert(untied, tmp_path / "Own.gguf"), base_weights=base,
                           quiet=True))
    got = v.tensor_f32("lm_head.weight").reshape(own.shape)
    assert np.linalg.norm(got - own) / np.linalg.norm(own) < 0.02
    assert json.loads(v.file_bytes("config.json"))["tie_word_embeddings"] is False


def test_untied_base_and_tied_file(tmp_path, gguf, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    base, _, ft, names = _pair(tmp_path, "llama")
    emb = ft["model.embed_tokens.weight"]
    both = _copy(base, tmp_path / "Both", {**st_read(base), "lm_head.weight": emb})
    f = _convert(_copy(base, tmp_path / "Tied", ft), tmp_path / "Tied.gguf")
    b = dp.base(both, "b.mbp", quiet=True)
    v = dp.open(b, dp.make(b, f, base_weights=both, quiet=True))
    assert _kinds(v) == dict.fromkeys(names, "lowrank")


def st_read(folder):
    return {n: st.to_f32(f.get(n)).copy() for n, f in st.open_model(folder).items()}


def test_chat_template_end_token_and_new_tokens(tmp_path, gguf, monkeypatch):
    pytest.importorskip("torch")
    from tokenizers import Tokenizer
    monkeypatch.chdir(tmp_path)
    base, _, ft, _ = _pair(tmp_path, "llama")
    _json(base, "generation_config.json", eos_token_id=151643, temperature=0.7)
    inst = _copy(base, tmp_path / "Inst", ft)
    for n in ("chat_template.jinja",):
        if os.path.exists(os.path.join(inst, n)):
            os.remove(os.path.join(inst, n))
    template = "{% for m in messages %}[{{ m['role'] }}] {{ m['content'] }}<|done|>{% endfor %}"
    tj = json.load(open(os.path.join(inst, "tokenizer.json"), encoding="utf-8"))
    new = 1 + max(t["id"] for t in tj["added_tokens"])
    entry = {**tj["added_tokens"][0], "id": new, "content": "<|done|>", "special": True}
    tj["added_tokens"].append(entry)
    with open(os.path.join(inst, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tj, f, ensure_ascii=False)
    tc = json.load(open(os.path.join(inst, "tokenizer_config.json"), encoding="utf-8"))
    if "added_tokens_decoder" in tc:
        tc["added_tokens_decoder"][str(new)] = {k: v for k, v in entry.items() if k != "id"}
    tc.update(chat_template=template, eos_token="<|done|>")
    with open(os.path.join(inst, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(tc, f, ensure_ascii=False)
    _json(inst, "config.json", eos_token_id=new)
    _json(inst, "generation_config.json", eos_token_id=new)
    b = dp.base(base, "b.mbp", quiet=True)
    v = dp.open(b, dp.make(b, _convert(inst, tmp_path / "Inst.gguf"), base_weights=base,
                           quiet=True))
    gen = json.loads(v.file_bytes("generation_config.json"))
    assert gen == {"eos_token_id": [new, 151643], "temperature": 0.7}
    got = json.loads(v.file_bytes("tokenizer_config.json"))
    assert got["eos_token"] == "<|done|>"
    stored = (v.file_bytes("chat_template.jinja").decode() if "chat_template.jinja" in v.files
              else got["chat_template"])
    assert stored == template
    t = Tokenizer.from_str(v.file_bytes("tokenizer.json").decode())
    assert t.token_to_id("<|done|>") == new
    assert t.encode("hi<|done|>").ids[-1] == new


def test_without_the_original_weights(tmp_path, gguf, monkeypatch, capsys):
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    base, folder, ft, names = _pair(tmp_path, "qwen2")
    f = _convert(folder, tmp_path / "FT.gguf")
    b = dp.base(base, "b.mbp", quiet=True)
    os.rename(base, tmp_path / "gone")               # else it is found by its name
    v = dp.open(b, dp.make(b, f))
    assert "--base-weights" in capsys.readouterr().err
    kinds = _kinds(v)
    assert set(names) <= set(kinds) and set(kinds.values()) <= {"grid4", "grid8"}
    n = names[1]
    assert np.linalg.norm(v.tensor_f32(n).reshape(ft[n].shape) - ft[n]) / np.linalg.norm(ft[n]) < 0.1


@pytest.mark.parametrize("options", [dict(method="grid4"), dict(method="auto-v2"),
                                     dict(max_kl=0.5)])
def test_methods_and_limits(tmp_path, gguf, options, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    base, folder, _, names = _pair(tmp_path, "llama")
    f = _convert(folder, tmp_path / "FT.gguf")
    b = dp.base(base, "b.mbp", quiet=True)
    v = dp.open(b, dp.make(b, f, base_weights=base, quiet=True, **options))
    assert set(_kinds(v)) <= set(names)
    assert sorted(os.listdir(tmp_path)) == ["Base", "FT", "FT.gguf", "FT.mdp", "b.mbp"]


def test_a_file_without_its_position_setting_is_pointed_out():
    """Some converters drop rope_theta; llama.cpp then takes 10000, right or wrong."""
    def notes(arch, **kv):
        return " ".join(I.notes(types.SimpleNamespace(
            arch=arch, tensors={}, get=lambda k, d=None: kv.get(k.split(".", 1)[1].replace(".", "_"), d))))
    assert "rope_theta" in notes("llama") and "--base" in notes("llama")
    assert notes("llama", rope_freq_base=1e5) == ""
    assert notes("gemma2") == ""                     # never written for these: it is 10000


def test_friendly_errors(tmp_path, gguf, monkeypatch, capsys):
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    base, folder, ft, _ = _pair(tmp_path, "llama")
    b = dp.base(base, "b.mbp", quiet=True)
    (tmp_path / "junk.gguf").write_bytes(b"not a model at all" * 9)
    with pytest.raises(ValueError, match="not a GGUF file"):
        dp.make(b, "junk.gguf", base_weights=base, quiet=True)
    good = (_convert(folder, tmp_path / "FT.gguf"))
    data = open(good, "rb").read()
    (tmp_path / "cut.gguf").write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="cut.gguf"):
        dp.make(b, "cut.gguf", base_weights=base, quiet=True)
    # a model of another size, and one of another family
    small = {k: v for k, v in ft.items() if ".layers.1." not in k}
    f = _convert(_copy(base, tmp_path / "Small", small, num_hidden_layers=1), tmp_path / "s.gguf")
    with pytest.raises(ValueError, match="doesn't fit"):
        dp.make(b, f, base_weights=base, quiet=True)
    # where only a normal model works, say how to get one
    assert cli.main(["base", good]) == 1
    assert "deltapack from-gguf" in capsys.readouterr().err
    assert cli.main(["make", "b.mbp", "missing.gguf"]) == 1
    assert "missing.gguf" in capsys.readouterr().err
    os.makedirs("taken")
    (tmp_path / "taken" / "x").write_text("mine")
    assert cli.main(["from-gguf", good, "-o", "taken", "--base", base]) == 1
    assert os.listdir("taken") == ["x"]
