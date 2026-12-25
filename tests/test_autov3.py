"""--method auto-v3 (SPEC §12): the fine-tune says itself where precision counts."""
import json
import os

import numpy as np
import pytest

import deltapack as dp
from deltapack import adaptive, autov3, cli, matter, st
from deltapack import pack as P
from conftest import save


def kinds(path):
    return {n: t["kind"] for n, t in json.loads(st.SafeFile(path).metadata["tensors"]).items()}


@pytest.fixture(scope="module")
def lm(tmp_path_factory):
    """A tiny model that has something to say, a fine-tune that changed all of it, and one
    that changed little. Made by hand: training one would take a while."""
    torch, tr = pytest.importorskip("torch"), pytest.importorskip("transformers")
    d = tmp_path_factory.mktemp("lm")
    cfg = tr.LlamaConfig(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
                         bos_token_id=1, eos_token_id=2, max_position_embeddings=256,
                         architectures=["LlamaForCausalLM"])
    torch.manual_seed(0)
    model = tr.AutoModelForCausalLM.from_config(cfg)
    base = {k: v.detach().numpy().astype(np.float32) for k, v in model.state_dict().items()
            if k != "lm_head.weight"}
    for k, w in base.items():                            # so that the layers have a say, and
        if w.ndim == 2:                                  # the scores differ from word to word
            w *= 7
    rng = np.random.default_rng(0)
    much, little = {}, {}
    for k, w in base.items():
        if w.ndim < 2:
            much[k] = little[k] = w
            continue
        much[k] = w + 0.3 * w.std() * rng.standard_normal(w.shape).astype(np.float32)
        little[k] = w
        if k.endswith("down_proj.weight"):
            u, v = rng.standard_normal((len(w), 1)), rng.standard_normal((1, w.shape[1]))
            little[k] = (w + 0.05 * w.std() * u @ v).astype(np.float32)
    out = {}
    for name, ws in (("base", base), ("much", much), ("little", little)):
        os.makedirs(d / name)
        st.write(str(d / name / "model.safetensors"), ws)
        model.config.save_pretrained(d / name)
        out[name] = str(d / name)
    out["pack"] = dp.base(out["base"], str(d / "b.mbp"), quiet=True)
    out["v3"] = dp.make(out["pack"], out["much"], str(d / "v3.mdp"), method="auto-v3",
                        base_weights=out["base"], quiet=True)
    # auto itself takes other ways for layers this small. grid4 is what it does to large ones.
    out["grid4"] = dp.make(out["pack"], out["much"], str(d / "grid4.mdp"), method="grid4", quiet=True)
    return out


@pytest.fixture(autouse=True)
def short_texts(monkeypatch):
    monkeypatch.setattr(matter, "TEXTS", 24)
    monkeypatch.setattr(matter, "LENGTH", 24)


def kl(lm, path, seed=5):
    """The distance of base + delta from the fine-tune, on texts the encoder didn't see."""
    import torch
    x = torch.randint(3, 96, (16, 24), generator=torch.Generator().manual_seed(seed))
    v = P.Applied(lm["pack"], path)
    return adaptive._kl(v, lm["much"], [r[None] for r in x])[0]


def test_smaller_and_closer_than_auto(lm):
    assert "fine" in kinds(lm["v3"]).values()
    assert os.path.getsize(lm["v3"]) < 0.7 * os.path.getsize(lm["grid4"])
    assert kl(lm, lm["v3"]) < 0.8 * kl(lm, lm["grid4"])


def test_the_delta_says_how_it_was_made(lm):
    m = st.SafeFile(lm["v3"]).metadata
    assert m["method"] == "auto-v3" and json.loads(m["auto_v3"])["price"] > 0
    P.verify_delta(lm["v3"])
    P.Applied(lm["pack"], lm["v3"]).verify()


def test_the_model_can_be_rebuilt_and_loaded(lm, tmp_path):
    import torch
    v = P.Applied(lm["pack"], lm["v3"])
    out = dp.get(lm["pack"], lm["v3"], out=str(tmp_path / "m"), quiet=True)
    t = st.open_model(out)
    from deltapack.torch_backend import state_dict
    loaded = state_dict(v)
    for n in v.tensors:
        assert np.array_equal(st.to_f32(t[n].get(n)), v.tensor_f32(n)), n
        assert torch.equal(loaded[n].float(), torch.from_numpy(np.array(v.tensor_f32(n)))), n
    packed = dp.get(lm["pack"], lm["v3"], out=str(tmp_path / "m.mbp"), quiet=True)
    assert P.Pack(packed).root == v.root


def test_small_edits_stay_as_auto_stores_them(lm, tmp_path, monkeypatch):
    """And then the model doesn't have to run: no PyTorch, no waiting."""
    monkeypatch.setattr(matter, "load", lambda *a, **k: pytest.fail("nothing to measure here"))
    a, b = (dp.make(lm["pack"], lm["little"], str(tmp_path / m), method=m, quiet=True,
                    base_weights=lm["base"]) for m in ("auto", "auto-v3"))
    assert kinds(a) == kinds(b) and "lowrank" in kinds(b).values()
    assert st.SafeFile(a).metadata["root_sha256_out"] == st.SafeFile(b).metadata["root_sha256_out"]


def test_without_the_original_weights(lm, tmp_path, monkeypatch):
    out = dp.make(lm["pack"], lm["much"], str(tmp_path / "d.mdp"), method="auto-v3", quiet=True)
    assert "fine" in kinds(out).values()
    monkeypatch.setattr(dp.api, "_parent_weights", lambda parent: None)
    out = dp.make(lm["pack"], lm["much"], str(tmp_path / "e.mdp"), method="auto-v3", quiet=True)
    assert "fine" in kinds(out).values() and kl(lm, out) < 0.8 * kl(lm, lm["grid4"])
    # the base itself changed nothing, also if nobody can say so
    out = dp.make(lm["pack"], lm["base"], str(tmp_path / "f.mdp"), method="auto-v3", quiet=True)
    assert "fine" not in kinds(out).values()
    assert P.Applied(lm["pack"], out).root == P.Pack(lm["pack"]).root


@pytest.mark.parametrize("share", [0.8, 1.6])
def test_a_size_to_keep_to(lm, tmp_path, share):
    want = int(share * os.path.getsize(lm["v3"]))
    out = dp.make(lm["pack"], lm["much"], str(tmp_path / "d.mdp"), method="auto-v3", quiet=True,
                  base_weights=lm["base"], target_size=want)
    assert 0.85 * want < os.path.getsize(out) <= want
    assert (kl(lm, out) < kl(lm, lm["v3"])) == (share > 1)


def test_a_size_that_is_too_small(lm, tmp_path):
    with pytest.raises(ValueError, match="too small"):
        dp.make(lm["pack"], lm["much"], str(tmp_path / "d.mdp"), method="auto-v3", quiet=True,
                base_weights=lm["base"], target_size=3000)
    assert not os.path.exists(tmp_path / "d.mdp")


def test_a_quality_to_keep_to(lm, tmp_path, monkeypatch):
    made = {}
    for most in (0.2, 0.05):
        out = dp.make(lm["pack"], lm["much"], str(tmp_path / f"{most}.mdp"), method="auto-v3",
                      quiet=True, base_weights=lm["base"], max_kl=most)
        assert float(st.SafeFile(out).metadata["kl"]) <= most
        made[most] = os.path.getsize(out)
    assert made[0.05] > made[0.2]
    monkeypatch.setattr(autov3, "ROUNDS", 2)
    with pytest.raises(ValueError, match="KL"):
        dp.make(lm["pack"], lm["much"], str(tmp_path / "d.mdp"), method="auto-v3", quiet=True,
                base_weights=lm["base"], max_kl=1e-12)
    assert not os.path.exists(tmp_path / "d.mdp")


@pytest.mark.parametrize("kw", [dict(optimize="size"), dict(max_error=0.1),
                                dict(eval_text="x.txt"), dict(calib="x.npz")])
def test_options_of_other_methods_are_refused(lm, tmp_path, kw):
    with pytest.raises((ValueError, OSError)):
        dp.make(lm["pack"], lm["much"], str(tmp_path / "d.mdp"), method="auto-v3", quiet=True, **kw)


def test_a_model_that_cant_run_is_told_so(tmp_path, pair):
    """No config.json: not a model that could write anything."""
    pack, rng = dp.base(pair[0], str(tmp_path / "b.mbp"), quiet=True), np.random.default_rng(3)
    ft = save(tmp_path / "f.safetensors", {
        n: w + 0.3 * w.std() * rng.standard_normal(w.shape).astype(np.float32)
        for n, w in pair[2].items()})
    with pytest.raises(ValueError, match="--method auto"):
        dp.make(pack, ft, str(tmp_path / "d.mdp"), method="auto-v3", quiet=True,
                base_weights=pair[0])


def test_files_with_other_names(lm, tmp_path):
    """Some files name the layers without the "model." in front, or with more there."""
    import torch
    model, _ = matter.load(lm["much"], 1)
    texts = torch.randint(3, 96, (4, 24))
    n = "model.layers.0.mlp.up_proj.weight"
    want = matter.measure(model, texts, 1, {n: (128, 64)})
    for other in ("layers.0.mlp.up_proj.weight", "text.model.layers.0.mlp.up_proj.weight"):
        got = matter.measure(model, texts, 1, {other: (128, 64)}, {other})
        assert np.array_equal(got.rows[other], want.rows[n]) and got.inputs[other].shape == (64, 64)
    # not in the model, two that could be meant, another shape
    odd = {"layers.7.mlp.up_proj.weight": (128, 64), "up_proj.weight": (128, 64),
           "layers.0.mlp.up_proj.weight": (128, 32)}
    assert not matter.measure(model, texts, 1, odd).rows


def test_every_layer_of_a_gpt2_is_measured():
    """A table for the positions, layers that aren't Linear, and names without "transformer."."""
    torch, tr = pytest.importorskip("torch"), pytest.importorskip("transformers")
    model = tr.GPT2LMHeadModel(tr.GPT2Config(vocab_size=96, n_embd=32, n_layer=2, n_head=2,
                                             n_positions=64)).eval()
    names = {n.removeprefix("transformer."): tuple(p.shape) for n, p in model.named_parameters()
             if p.dim() == 2}
    m = matter.measure(model, torch.randint(3, 96, (4, 24)), 1, names)
    assert set(m.rows) == set(m.cols) == set(names)
    assert all((len(m.rows[n]), len(m.cols[n])) == s and m.rows[n].sum() > 0 for n, s in names.items())


def test_a_file_without_any_known_name_is_refused(lm, tmp_path, monkeypatch):
    """Without a measurement there is nothing to divide the bytes by."""
    monkeypatch.setattr(matter, "measure", lambda *a, **k: matter.Matter())
    with pytest.raises(ValueError, match="--method auto"):
        dp.make(lm["pack"], lm["much"], str(tmp_path / "d.mdp"), method="auto-v3", quiet=True,
                base_weights=lm["base"])


def test_more_deltas_on_top(lm, tmp_path):
    """auto-v3 leaves 8-bit layers: the next delta in a chain is made on those."""
    for method in ("auto", "grid4", "auto-v3", "auto-v2"):
        out = dp.make(lm["pack"], lm["little"], str(tmp_path / f"{method}.mdp"), on=(lm["v3"],),
                      method=method, base_weights=lm["much"], quiet=True)
        v = P.Applied(P.Applied(lm["pack"], lm["v3"]), out)
        v.verify()
        w = st.open_model(lm["little"])
        name = "model.layers.1.mlp.down_proj.weight"
        t = st.to_f32(w[name].get(name))
        assert np.abs(v.tensor_f32(name) - t).max() < 0.15 * np.abs(t).max(), method


def test_on_top_of_low_rank_layers(lm, tmp_path):
    first = dp.make(lm["pack"], lm["little"], str(tmp_path / "1.mdp"), base_weights=lm["base"],
                    quiet=True)
    out = dp.make(lm["pack"], lm["much"], str(tmp_path / "2.mdp"), on=(first,), method="auto-v3",
                  base_weights=lm["little"], quiet=True)
    P.Applied(P.Applied(lm["pack"], first), out).verify()
    assert "fine" in kinds(out).values()


def test_merging_and_strength(lm, tmp_path):
    little = dp.make(lm["pack"], lm["little"], str(tmp_path / "l.mdp"), base_weights=lm["base"],
                     quiet=True)
    out = str(tmp_path / "m.mdp")
    dp.merge(lm["pack"], lm["v3"], little, out=out, quiet=True)
    b, x, y, m = (v.tensor_f32 for v in (P.Pack(lm["pack"]), P.Applied(lm["pack"], lm["v3"]),
                                         P.Applied(lm["pack"], little), P.Applied(lm["pack"], out)))
    for n in P.Pack(lm["pack"]).tensors:
        want = x(n) + y(n) - b(n)
        assert np.abs(m(n) - want).max() <= 0.02 * np.abs(want).max() + 1e-6, n
    dp.merge(lm["pack"], lm["v3"], out=out, strength=0.5, quiet=True)
    half = P.Applied(lm["pack"], out).tensor_f32
    for n in P.Pack(lm["pack"]).tensors:
        want = b(n) + 0.5 * (x(n) - b(n))
        assert np.abs(half(n) - want).max() <= 0.02 * np.abs(want).max() + 1e-6, n


def test_a_changed_byte_is_found(lm, tmp_path):
    path = str(tmp_path / "d.mdp")
    data = bytearray(open(lm["v3"], "rb").read())
    data[-2000] ^= 1
    open(path, "wb").write(data)
    with pytest.raises((P.IntegrityError, st.FormatError, ValueError)):
        P.verify_delta(path)


def test_the_command(lm, tmp_path, capsys):
    out = str(tmp_path / "d.mdp")
    assert cli.main(["make", lm["pack"], lm["much"], "-o", out, "--method", "auto-v3",
                     "--base-weights", lm["base"]]) == 0
    assert "fine" in capsys.readouterr().err
    assert cli.main(["info", out]) == 0


def test_base_packs_with_other_groups(lm, tmp_path):
    for group, finer in ((64, True), (16, False)):
        pack = dp.base(lm["base"], str(tmp_path / f"{group}.mbp"), group=group, output_bits=4,
                       quiet=True)
        out = dp.make(pack, lm["much"], str(tmp_path / f"{group}.mdp"), method="auto-v3",
                      base_weights=lm["base"], quiet=True)
        P.Applied(pack, out).verify()
        assert ("fine" in kinds(out).values()) == finer


def test_a_grown_vocabulary(lm, tmp_path):
    """New and resized tensors are stored as auto stores them."""
    import shutil
    folder = str(tmp_path / "grown")
    shutil.copytree(lm["much"], folder)
    ws = {n: np.array(st.to_f32(f[n].get(n) if hasattr(f, "keys") else f.get(n)))
          for n, f in st.open_model(lm["much"]).items()}
    n = "model.embed_tokens.weight"
    ws[n] = np.concatenate([ws[n], ws[n][:32]])
    st.write(os.path.join(folder, "model.safetensors"), ws)
    with open(os.path.join(folder, "config.json")) as f:
        cfg = json.load(f)
    cfg["vocab_size"] = 128
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump(cfg, f)
    out = dp.make(lm["pack"], folder, str(tmp_path / "d.mdp"), method="auto-v3",
                  base_weights=lm["base"], quiet=True)
    P.Applied(lm["pack"], out).verify()
    assert kinds(out)[n] == "q8g" and "fine" in kinds(out).values()
