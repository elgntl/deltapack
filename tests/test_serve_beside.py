"""`deltapack serve` keeps low-rank deltas beside the base: switching to them rewrites no
weights, and the answers are those of the model loaded whole."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import deltapack as dp  # noqa: E402
from deltapack import serve as S  # noqa: E402
from deltapack.pack import IntegrityError  # noqa: E402
from test_serve import _model  # noqa: E402

IDS = torch.tensor([[1, 9, 12, 7, 20, 15, 8]])


def lora(seed, size=1.0, where=("_proj",)):
    """A change of rank 2 in the attention and MLP weights, as a LoRA fine-tune makes."""
    def tweak(m):
        g = torch.Generator().manual_seed(seed)
        for n, p in m.named_parameters():
            if any(w in n for w in where):
                u, v = torch.randn(p.shape[0], 2, generator=g), torch.randn(2, p.shape[1], generator=g)
                p.add_(u @ v * p.std() * 0.3 * size)
    return tweak


def both(*tweaks):
    return lambda m: [t(m) for t in tweaks]


def full(m):
    g = torch.Generator().manual_seed(5)
    for n, p in m.named_parameters():
        if "layers.1" in n or n == "lm_head.weight":
            p.add_(torch.randn(p.shape, generator=g) * p.std() * 0.5)


@pytest.fixture(scope="module")
def p(tmp_path_factory):
    t = tmp_path_factory.mktemp("beside")
    f = {k: _model(t / k, 0, tweak) for k, tweak in {
        "B": None, "one": lora(1), "two": lora(2), "both": both(lora(1), lora(2)), "full": full,
        "full-one": both(full, lora(1)), "full-two": both(full, lora(2))}.items()}
    base = dp.base(f["B"], str(t / "b.mbp"), quiet=True)

    def make(name, method, on=(), parent="B"):
        return dp.make(base, f[name], str(t / f"{name}.mdp"), on=on, method=method,
                       base_weights=f[parent], quiet=True)
    d = {"base": base, "one": make("one", "lowrank"), "two": make("two", "lowrank"),
         "full": make("full", "grid4")}
    d["both"] = make("both", "lowrank", (d["one"],), "one")
    for k in ("full-one", "full-two"):
        d[k] = make(k, "lowrank", (d["full"],), "full")
    return d


def server(p, dtype=torch.float32):
    specs = [f"{k}={p[k]}" for k in ("one", "two", "full")]
    specs += [f"both={p['one']},{p['both']}"]
    specs += [f"{k}={p['full']},{p[k]}" for k in ("full-one", "full-two")]
    return S.Server(p["base"], specs, device="cpu", dtype=dtype, quiet=True)


def logits(model):
    with torch.no_grad():
        return model(IDS).logits.float()


def loaded(p, *names, dtype=torch.float32, **kw):
    return logits(dp.load(p["base"], *(p[n] for n in names), device="cpu", dtype=dtype, **kw)[0])


@pytest.fixture
def reads(monkeypatch):
    """The names of the tensors decoded to rewrite weights."""
    out, tensor = [], S.TB.tensor

    def counted(view, name, *a, **kw):
        out.append(name)
        return tensor(view, name, *a, **kw)
    monkeypatch.setattr(S.TB, "tensor", counted)
    return out


def test_low_rank_deltas_leave_the_base_alone(p, reads):
    srv = server(p)
    before = {n: t.detach().clone() for n, t in srv.params.items()}
    plain = logits(srv.model)
    for name in ("one", "two", "both"):
        srv.activate(name)
        got = logits(srv.model)
        want = loaded(p, *(("one", "both") if name == "both" else (name,)))
        assert (want - plain).abs().max() > 0.1, "the delta must matter for this test"
        torch.testing.assert_close(got, want, atol=2e-3, rtol=0)
    srv = server(p)
    reads.clear()                                     # `loaded` reads, the server must not
    for name in ("one", "two", "both", "one", "base"):
        srv.activate(name)
    assert reads == []
    assert all(torch.equal(t, before[n]) for n, t in srv.params.items())
    assert torch.equal(logits(srv.model), plain)      # nothing of a delta stays behind


def test_strength(p):
    srv = server(p)
    for s in (0.5, 1.5, -1.0):
        srv.activate("one", s)
        torch.testing.assert_close(logits(srv.model), loaded(p, "one", strength=s), atol=2e-3, rtol=0)
    srv.activate("both", 0.5)                         # scales the last delta of a chain
    torch.testing.assert_close(logits(srv.model), loaded(p, "one", "both", strength=0.5), atol=2e-3, rtol=0)
    srv.activate("one", 0.0)
    assert torch.equal(logits(srv.model), loaded(p))


def test_on_top_of_a_full_fine_tune(p, reads):
    srv = server(p)
    want = {k: loaded(p, "full", k) for k in ("full-one", "full-two")}
    want["full"] = loaded(p, "full")
    want["one"] = loaded(p, "one")
    reads.clear()
    srv.activate("full-one")
    assert reads and len(reads) == len(set(reads))    # the full fine-tune's weights, once
    torch.testing.assert_close(logits(srv.model), want["full-one"], atol=2e-3, rtol=0)
    reads.clear()
    for k in ("full-two", "full", "full-one"):
        srv.activate(k)
        torch.testing.assert_close(logits(srv.model), want[k], atol=2e-3, rtol=0)
    assert reads == []                                # they share those weights
    srv.activate("one")
    torch.testing.assert_close(logits(srv.model), want["one"], atol=2e-3, rtol=0)
    srv.activate("base")
    assert torch.equal(logits(srv.model), loaded(p))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision(p, dtype):
    srv = server(p, dtype)
    plain = logits(srv.model)
    srv.activate("one")
    want = loaded(p, "one")
    assert (logits(srv.model) - want).abs().mean() < 0.1 * (plain - want).abs().mean()
    assert srv.model(IDS).logits.dtype == dtype


def test_tied_weights_are_rewritten(tmp_path):
    """A table that is also the output layer is used twice: beside only one of them is wrong."""
    def tied(path, tweak=None):
        _model(path, 0)
        cfg = transformers.AutoConfig.from_pretrained(path)
        cfg.tie_word_embeddings = True
        torch.manual_seed(3)
        m = transformers.LlamaForCausalLM(cfg)
        with torch.no_grad():
            tweak and tweak(m)
        m.save_pretrained(path)
        return str(path)
    b, f = tied(tmp_path / "B"), tied(tmp_path / "F", lora(1, where=("_proj", "embed")))
    base = dp.base(b, str(tmp_path / "b.mbp"), output_bits=4, quiet=True)
    delta = dp.make(base, f, str(tmp_path / "f.mdp"), method="lowrank", base_weights=b, quiet=True)
    assert dp.open(base, delta, quiet=True).dtensors["model.embed_tokens.weight"]["kind"] == "lowrank"
    srv = S.Server(base, [f"f={delta}"], device="cpu", quiet=True)
    srv.activate("f")
    torch.testing.assert_close(logits(srv.model), logits(dp.load(base, delta, device="cpu")[0]),
                               atol=2e-3, rtol=0)


def test_a_damaged_delta_is_refused(p, monkeypatch):
    srv = server(p)
    srv.activate("two")
    d = srv.views["one"].d
    get = d.get_bytes
    monkeypatch.setattr(d, "get_bytes", lambda k: get(k)[:-1] + b"\x01" if k.endswith("::U") else get(k))
    with pytest.raises(IntegrityError, match="hash mismatch"):
        srv.activate("one")
    srv.activate("base")
    assert torch.equal(logits(srv.model), loaded(p))
    srv.activate("two")
    torch.testing.assert_close(logits(srv.model), loaded(p, "two"), atol=2e-3, rtol=0)


def test_memory_for_kept_deltas_is_limited(p):
    srv = server(p)
    for k in ("one", "two", "both"):
        srv.activate(k)
    one = sum(t.numel() * t.element_size() for uv in srv.kept[srv.views["one"].root].values() for t in uv)
    assert len(srv.kept) == 3                         # both = one + its own layer
    srv.keep_bytes = 2 * one
    srv.activate("two")
    srv.activate("one")
    assert list(srv.kept) == [srv.views["two"].root, srv.views["one"].root]
    srv.keep_bytes = 0
    srv.activate("both")                              # what is in use always stays
    assert set(srv.kept) == {srv.views["one"].root, srv.views["both"].root}
    torch.testing.assert_close(logits(srv.model), loaded(p, "one", "both"), atol=2e-3, rtol=0)
