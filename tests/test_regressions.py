"""Regression tests for bugs found in 0.5.0 (fixed in 0.5.1): a changed source
model, standalone checks of whole tensors, template-only deltas, zero groups in
8-bit layers, measure and pick-base estimates, low-rank checks, and the server's
failed swaps and stop strings. The two server tests need deltapack[torch]."""

from pathlib import Path

import numpy as np
import pytest

import deltapack as dp
from deltapack import cli, methods, pack, quant, st
from deltapack.measure import measure
from deltapack.pick import pick_base


def model(folder, weights, template=None):
    folder.mkdir(exist_ok=True)
    st.write(str(folder / "model.safetensors"), weights)
    if template is not None:
        (folder / "chat_template.jinja").write_bytes(template.encode())   # same on Windows
    return str(folder)


def test_replaced_source_folder_cannot_silently_erase_update(tmp_path, monkeypatch, capsys):
    """The folder a base pack was made from later holds other weights: found by
    itself, it is not trusted (grid4 instead); given by hand, it is refused."""
    monkeypatch.chdir(tmp_path)
    initial = {"linear.weight": np.zeros((32, 64), np.float32)}
    target = {"linear.weight": np.ones((32, 64), np.float32)}
    source = model(tmp_path / "source", initial)
    base = dp.base(source, quiet=True)
    model(tmp_path / "source", target)
    ft = model(tmp_path / "ft", target)
    delta = dp.make(base, ft)
    assert "has changed since the pack this delta goes on was made" in capsys.readouterr().err
    assert dp.info(delta)["kinds"] == {"grid4": 1}
    view = dp.open(base, delta)
    view.verify()
    assert np.allclose(view.tensor_f32("linear.weight"), 1.0, atol=0.01)
    with pytest.raises(pack.SourceMismatch, match="--base-weights"):
        dp.make(base, ft, "given.mdp", base_weights=source, quiet=True)
    assert not list(tmp_path.glob("given.mdp*"))
    with pytest.raises(pack.SourceMismatch):           # asked for lowrank: no quiet fallback
        dp.make(base, ft, "lr.mdp", method="lowrank", quiet=True)


@pytest.mark.parametrize("kind", ["raw", "q4g", "q8g"])
def test_verify_checks_self_contained_replacements(tmp_path, kind):
    """A damaged new tensor should fail both standalone and applied checks."""
    common = {"norm.weight": np.ones(32, np.float32)}
    if kind == "q8g":
        common["lm_head.weight"] = np.ones((4, 64), np.float32)  # resized head
    base = dp.base(model(tmp_path / "b", common), str(tmp_path / "b.mbp"), quiet=True)
    key = "lm_head.weight" if kind == "q8g" else "new.weight"
    shape = (32,) if kind == "raw" else (8, 64)
    ft = model(tmp_path / "f", {**common, key: np.ones(shape, np.float32)})
    delta = dp.make(base, ft, str(tmp_path / "f.mdp"), method="grid4", quiet=True)
    assert dp.info(delta)["kinds"].get(kind) == 1
    dp.open(base, delta).verify()
    assert cli.main(["verify", delta]) == 0
    data = bytearray(Path(delta).read_bytes())
    data[-1] ^= 1  # Simulate one bit of storage corruption in our temporary file.
    damaged = tmp_path / "damaged.mdp"
    damaged.write_bytes(data)
    with pytest.raises((dp.IntegrityError, ValueError)):
        dp.open(base, str(damaged)).verify()
    assert cli.main(["verify", str(damaged)]) != 0, f"verify accepted a damaged {kind} tensor"


def test_template_only_delta_resolves_when_sorted_before_base(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    same = {"linear.weight": np.ones((32, 32), np.float32)}
    base = dp.base(model(tmp_path / "b", same, "v1"), "z-base.mbp", quiet=True)
    delta = dp.make(base, model(tmp_path / "f", same, "v2"), "a-update.mdp",
                    base_weights=str(tmp_path / "b"), quiet=True)
    assert dp.open(base, delta).file_bytes("chat_template.jinja") == b"v2"
    assert dp.open(delta).file_bytes("chat_template.jinja") == b"v2"


def test_grid8_zero_group_can_become_nonzero():
    """The placeholder scale of a zero block is unsuitable for new small values."""
    base = np.zeros((1, 64), np.float32)
    base[:, 32:] = 0.05
    ft = base.copy()
    ft[:, :32] = 0.02
    q, s = quant.quantize8(base)
    streams = quant.grid8_encode(q, s, ft, codec="zlib")
    got = quant.dequant(*quant.grid8_apply(q, s, streams), 32)
    expected = quant.dequant(*quant.quantize8(ft), 32)
    np.testing.assert_allclose(got, expected, atol=0.0002, rtol=0)


def test_measure_does_not_score_erased_update_as_perfect(tmp_path):
    w = np.ones((64, 64), np.float32)
    base = model(tmp_path / "b", {"linear.weight": w})
    ft = model(tmp_path / "f", {"linear.weight": w + np.float32(0.0001)})
    summary = measure(base, ft, group=32, log=lambda *_: None)["summary"]
    assert summary["codes_changed_on_base_grid"] == 0
    score = summary["by_method"]["grid4"]["update_cosine"]
    assert score is None or score == 0, f"No change survived, reported score = {score}"


def test_base_picker_recognizes_two_close_checkpoints(tmp_path, monkeypatch):
    """Every update is full rank. Two of the three checkpoints are close."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(999)
    b = rng.standard_normal((256, 256)).astype(np.float32) * 0.02
    a = rng.standard_normal(b.shape).astype(np.float32) * 0.02
    c = b + rng.standard_normal(b.shape).astype(np.float32) * 0.0003
    paths = ["A.safetensors", "B.safetensors", "C.safetensors"]
    for src, w in zip(paths, (a, b, c)):
        st.write(src, {"w.weight": w})
    report = pick_base(paths, sample=1.0, log=None)
    actual = {}
    for src in paths:
        bp = dp.base(src, "one.mbp", quiet=True)
        actual[src] = 0
        for ft in paths:
            if ft != src:
                d = dp.make(bp, ft, "one.mdp", base_weights=src, quiet=True)
                actual[src] += Path(d).stat().st_size
    estimated = {r["base"]: r["total_delta_bytes"] for r in report["candidates"]}
    chosen = report["recommended_base"]
    # Either member of the close pair is a good choice in this example.
    assert chosen in paths[1:], (chosen, estimated, actual)


def test_lowrank_is_materialized_once(tmp_path, monkeypatch):
    """The validation pass should check lengths without multiplying U by V."""
    w = np.zeros((64, 64), np.float32)
    src = model(tmp_path / "b", {"linear.weight": w})
    ft = model(tmp_path / "f", {"linear.weight": w + 1})
    base = dp.base(src, str(tmp_path / "b.mbp"), quiet=True)
    delta = dp.make(base, ft, str(tmp_path / "f.mdp"), method="lowrank",
                    base_weights=src, quiet=True)
    calls = []
    original = methods.lowrank_decode

    def counted(streams, shape, meta):
        calls.append(shape)
        return original(streams, shape, meta)

    monkeypatch.setattr(methods, "lowrank_decode", counted)
    view = pack.Applied(base, delta)
    np.testing.assert_allclose(view.tensor_f32("linear.weight"), 1, atol=0.01)
    assert len(calls) <= 1, f"Full low-rank products performed = {len(calls)}"


@pytest.fixture
def server(tmp_path):
    """A real two-layer Llama, locally generated with a tiny tokenizer."""
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from deltapack.serve import Server

    words = ["<unk>", "<s>", "</s>", "hello", "world", "the", "cat", "sat", "on", "mat"]
    tk = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = tr.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>",
                                    bos_token="<s>", eos_token="</s>")
    cfg = tr.LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         tie_word_embeddings=False, bos_token_id=1, eos_token_id=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        m = tr.LlamaForCausalLM(cfg)
    for folder in ("b", "f"):
        if folder == "f":
            with torch.no_grad():
                m.model.layers[0].input_layernorm.weight.add_(0.25)
                m.model.layers[1].input_layernorm.weight.add_(0.5)
        m.save_pretrained(tmp_path / folder)
        tok.save_pretrained(tmp_path / folder)
    base = dp.base(str(tmp_path / "b"), str(tmp_path / "b.mbp"), quiet=True)
    delta = dp.make(base, str(tmp_path / "f"), str(tmp_path / "f.mdp"),
                    base_weights=str(tmp_path / "b"), quiet=True)
    return Server(base, [f"ft={delta}"], device="cpu", quiet=True)


def test_failed_swap_cannot_leave_other_weights_live(server, monkeypatch):
    """An injected read failure on the second changed parameter models an I/O error."""
    from deltapack import serve

    before = {k: v.detach().clone() for k, v in server.params.items()}
    original = serve.TB.tensor
    reads = []

    def fail_once(*args, **kwargs):
        reads.append(args[1])
        if len(reads) == 2:
            raise OSError("simulated second tensor read failure")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(serve.TB, "tensor", fail_once)
        with pytest.raises(OSError, match="simulated"):
            server.activate("ft")
    server.activate("base")
    mismatches = [k for k, v in server.params.items() if not server.torch.equal(v, before[k])]
    assert not mismatches, f"Server says {server.current}, stale tensors = {mismatches}"


def test_streaming_respects_stop_across_chunks(server, monkeypatch):
    """Use the real Transformers streamer with deterministic tokens."""
    torch = server.torch

    def scripted(input_ids, streamer=None, **kwargs):
        # Tokens decode to 'hello world the cat'. End exactly at the stop string.
        ids = torch.tensor([[3, 4, 5, 6]], device=input_ids.device)
        if streamer is not None:
            streamer.put(input_ids)
            for token in ids[0]:
                streamer.put(token.reshape(1))
            streamer.end()
        return torch.cat((input_ids, ids), dim=1)

    monkeypatch.setattr(server.model, "generate", scripted)
    args = ("base", [1], 8, 0.0, 1.0, ["the cat"])
    plain, *_ = server.generate(*args)
    chunks = []
    server.generate(*args, stream_cb=chunks.append)
    assert plain == "hello world "
    assert "".join(chunks) == plain


def test_resized_output_layer_keeps_old_rows(tmp_path):
    """Added vocabulary rows: the old rows come back bit for bit and the new ones as
    a fresh 8-bit layer would code them. (The delta carries the whole layer today;
    storing only the added rows would be far smaller.)"""
    key = "lm_head.weight"
    orig = np.random.default_rng(5).normal(size=(4096, 512)).astype(np.float32) * 0.02
    new_rows = orig[:4] * 2
    src = model(tmp_path / "b", {key: orig})
    ft = model(tmp_path / "f", {key: np.vstack((orig, new_rows))})
    base = dp.base(src, str(tmp_path / "b.mbp"), quiet=True)
    delta = dp.make(base, ft, str(tmp_path / "f.mdp"), base_weights=src, quiet=True)
    full = dp.open(base, delta)
    full.verify()
    q0, s0 = dp.open(base).q8g(key)
    q1, s1 = quant.quantize8(new_rows)
    q, s = full.q8g(key)
    np.testing.assert_array_equal(q, np.vstack((q0, q1)))
    np.testing.assert_array_equal(s, np.vstack((s0, s1)))
