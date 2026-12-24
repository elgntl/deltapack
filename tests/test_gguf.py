"""GGUF export: Q4_0 is an exact copy of the q4g codes, and a whole exported model
matches llama.cpp's own converter tensor by tensor (names, row order, metadata).

Needs llama.cpp's converter (downloaded once, pinned; or DELTAPACK_LLAMA_CPP) and,
for the model tests, torch and a Qwen2.5 tokenizer (from the Hub, or a folder in
DELTAPACK_TEST_TOKENIZER)."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import deltapack as dp
from deltapack import gguf_export as G
from deltapack import quant as Q
from deltapack import st


@pytest.fixture(scope="module")
def gguf():
    try:
        return G._gguf(G.llama_cpp_dir())
    except Exception as e:  # no network and no checkout
        pytest.skip(f"llama.cpp converter not available: {e}")


def test_q4_0_blocks_exact(gguf):
    from gguf.quants import dequantize
    rng = np.random.default_rng(0)
    for group in (32, 64, 128):
        w = rng.standard_normal((24, 256)).astype(np.float32)
        q, s = Q.quantize(w, group)
        blocks = G.q4_0_blocks(q, s, group)
        got = dequantize(blocks, gguf.GGMLQuantizationType.Q4_0).reshape(q.shape)
        want = q.astype(np.float32) * np.repeat(s.astype(np.float32), group, axis=1)
        assert np.array_equal(got, want)


def test_q6_k_layout_and_error(gguf):
    from gguf.quants import dequantize, quantize
    rng = np.random.default_rng(3)
    w = (rng.standard_normal((40, 512)) * 0.02).astype(np.float32)
    w[1, :256] = 0                                        # an all-zero block
    w[2, 7] = 0.4                                         # an outlier
    blocks = G.q6_k_quantize(w)
    assert blocks.shape == (40, 2 * 210)
    got = dequantize(blocks, gguf.GGMLQuantizationType.Q6_K).reshape(w.shape)
    q8 = dequantize(quantize(w, gguf.GGMLQuantizationType.Q8_0),
                    gguf.GGMLQuantizationType.Q8_0).reshape(w.shape)
    err = lambda x: np.linalg.norm(x - w) / np.linalg.norm(w)
    assert err(got) < 0.025 and err(got) < 5 * err(q8)    # 6 bits: ~4x Q8_0's error
    assert np.all(got[1, :256] == 0)
    with pytest.raises(ValueError, match="multiple of 256"):
        G.q6_k_quantize(w[:, :128])


def test_qk_perm_matches_llama_cpp(gguf):
    pytest.importorskip("torch")
    sys.path.insert(0, G.llama_cpp_dir())
    try:
        from conversion.llama import LlamaModel
    except Exception as e:
        pytest.skip(f"llama.cpp converter not importable: {e}")
    finally:
        sys.path.pop(0)
    import torch
    rows, n_head = 48, 6
    w = torch.arange(rows, dtype=torch.float32)[:, None].repeat(1, 4)
    ref = LlamaModel.permute(w, n_head, n_head)[:, 0].numpy().astype(int)
    assert np.array_equal(G._qk_perm(rows, n_head), ref)


def _tokenizer_dir(kind="qwen"):
    """A Qwen2.5 (byte-level BPE) or a SentencePiece tokenizer folder."""
    d = os.environ.get("DELTAPACK_TEST_TOKENIZER" if kind == "qwen" else
                       "DELTAPACK_TEST_SP_TOKENIZER")
    if d:
        return d
    try:
        from huggingface_hub import snapshot_download
        if kind == "qwen":
            return snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",
                                     allow_patterns=["tokenizer*", "vocab.json", "merges.txt"])
        return snapshot_download("hf-internal-testing/llama-tokenizer")
    except Exception as e:
        pytest.skip(f"no tokenizer: {e}")


# test models: HF class, model_type, tokenizer, and what is special about them
ARCHS = {
    "llama": dict(cls="LlamaForCausalLM", mt="llama", tok="qwen"),
    "llama-bias": dict(cls="LlamaForCausalLM", mt="llama", tok="qwen", bias="qkvo",
                       cfg={"attention_bias": True}),
    "qwen2": dict(cls="Qwen2ForCausalLM", mt="qwen2", tok="qwen", bias="qkv"),
    "mistral": dict(cls="MistralForCausalLM", mt="mistral", tok="sp",
                    cfg={"sliding_window": 4096}),
    "gemma": dict(cls="GemmaForCausalLM", mt="gemma", tok="sp", cfg={"head_dim": 32}),
    "gemma2": dict(cls="Gemma2ForCausalLM", mt="gemma2", tok="sp", ffn_norms=True,
                   cfg={"head_dim": 32, "attn_logit_softcapping": 50.0,
                        "final_logit_softcapping": 30.0, "sliding_window": 4096,
                        "query_pre_attn_scalar": 32}),
    "gemma3": dict(cls="Gemma3ForCausalLM", mt="gemma3_text", tok="qwen", ffn_norms=True,
                   qk_norm=True, cfg={"head_dim": 32, "sliding_window": 512,
                                      "sliding_window_pattern": 6, "rope_local_base_freq": 10000.0,
                                      "query_pre_attn_scalar": 32,
                                      "final_logit_softcapping": None,
                                      "attn_logit_softcapping": None}),
    "phi3": dict(cls="Phi3ForCausalLM", mt="phi3", tok="sp", fused=True, untied=True,
                 cfg={"original_max_position_embeddings": 4096, "rope_scaling": None}),
    "phi3-long": dict(cls="Phi3ForCausalLM", mt="phi3", tok="sp", fused=True, untied=True,
                      cfg={"original_max_position_embeddings": 4096,
                           "max_position_embeddings": 131072,
                           "rope_scaling": {"type": "longrope",
                                            "long_factor": [1.0 + i / 8 for i in range(16)],
                                            "short_factor": [1.0 + i / 32 for i in range(16)]}}),
}


def _tiny_model(path, arch, rng):
    a = ARCHS[arch]
    tok_dir = _tokenizer_dir(a["tok"])
    H, I, L, nh, nkv = 128, 256, 2, 4, 2
    V = 151936 if a["tok"] == "qwen" else 32000
    hd = H // nh
    t = {"model.embed_tokens.weight": rng.standard_normal((V, H)) * 0.02,
         "model.norm.weight": 1 + 0.1 * rng.standard_normal(H)}
    if a.get("untied"):
        t["lm_head.weight"] = rng.standard_normal((V, H)) * 0.02
    for i in range(L):
        p = f"model.layers.{i}."
        mats = [("self_attn.o_proj", (H, nh * hd)), ("mlp.down_proj", (H, I))]
        if a.get("fused"):
            mats += [("self_attn.qkv_proj", ((nh + 2 * nkv) * hd, H)),
                     ("mlp.gate_up_proj", (2 * I, H))]
        else:
            mats += [("self_attn.q_proj", (nh * hd, H)), ("self_attn.k_proj", (nkv * hd, H)),
                     ("self_attn.v_proj", (nkv * hd, H)), ("mlp.gate_proj", (I, H)),
                     ("mlp.up_proj", (I, H))]
        for n, shape in mats:
            t[p + n + ".weight"] = rng.standard_normal(shape) * 0.05
        for n in a.get("bias", ""):
            rows = {"q": nh * hd, "k": nkv * hd, "v": nkv * hd, "o": H}[n]
            t[p + f"self_attn.{n}_proj.bias"] = rng.standard_normal(rows) * 0.1
        norms = ["input_layernorm", "post_attention_layernorm"]
        if a.get("ffn_norms"):
            norms += ["pre_feedforward_layernorm", "post_feedforward_layernorm"]
        for n in norms:
            t[p + n + ".weight"] = 0.1 * rng.standard_normal(H) + (0 if "gemma" in arch else 1)
        if a.get("qk_norm"):
            for n in ("q_norm", "k_norm"):
                t[p + f"self_attn.{n}.weight"] = 0.1 * rng.standard_normal(hd)
    os.makedirs(path)
    st.write(os.path.join(path, "model.safetensors"),
             {k: v.astype(np.float32) for k, v in t.items()})
    cfg = {"architectures": [a["cls"]], "model_type": a["mt"], "hidden_size": H,
           "intermediate_size": I, "num_hidden_layers": L, "num_attention_heads": nh,
           "num_key_value_heads": nkv, "vocab_size": V, "rms_norm_eps": 1e-6,
           "rope_theta": 10000.0, "max_position_embeddings": 4096,
           "tie_word_embeddings": not a.get("untied"), "torch_dtype": "float32",
           "bos_token_id": 151643 if a["tok"] == "qwen" else 1,
           "eos_token_id": 151645 if a["tok"] == "qwen" else 2, **a.get("cfg", {})}
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(cfg, f)
    for n in os.listdir(tok_dir):
        if n.startswith(("tokenizer", "special_tokens")) or n in ("vocab.json", "merges.txt"):
            with open(os.path.join(tok_dir, n), "rb") as src, open(os.path.join(path, n), "wb") as d:
                d.write(src.read())
    return t


def _read(gguf, path):
    from unittest import mock
    from gguf.quants import dequantize
    # a tokenizer is hundreds of thousands of small slices, which are slow on a memmap
    with mock.patch("numpy.memmap", lambda p, mode: np.fromfile(p, np.uint8)):
        r = gguf.GGUFReader(path)
    ts = {x.name: dequantize(x.data, x.tensor_type).reshape(tuple(reversed(
        [int(d) for d in x.shape]))).astype(np.float32) for x in r.tensors}
    kv = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    return ts, kv


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_model_matches_llama_cpp_converter(tmp_path, gguf, arch, monkeypatch):
    pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    base_w = _tiny_model(str(tmp_path / "base"), arch, rng)

    # a fine-tune with a rank-2 change on two weights -> a lowrank delta
    ft = dict(base_w)
    two = ("model.layers.0.self_attn.qkv_proj.weight" if ARCHS[arch].get("fused") else
           "model.layers.0.self_attn.q_proj.weight", "model.layers.1.mlp.down_proj.weight")
    for n in two:
        w = base_w[n]
        ft[n] = w + 0.3 * rng.standard_normal((w.shape[0], 2)) @ rng.standard_normal((2, w.shape[1]))
    os.makedirs(tmp_path / "ft")
    st.write(str(tmp_path / "ft" / "model.safetensors"), {k: v.astype(np.float32) for k, v in ft.items()})
    for n in os.listdir(tmp_path / "base"):
        if n != "model.safetensors":
            (tmp_path / "ft" / n).write_bytes((tmp_path / "base" / n).read_bytes())

    monkeypatch.chdir(tmp_path)
    b = dp.base(str(tmp_path / "base"), "base.mbp", quiet=True)
    d = dp.make(b, str(tmp_path / "ft"), "ft.mdp", method="lowrank",
                base_weights=str(tmp_path / "base"), quiet=True)
    r = dp.gguf(b, d, out="out.gguf", lora=True, quiet=True)
    assert r["merged"] == [] and r["adapter_tensors"] == 2
    m = dp.gguf(b, d, out="merged.gguf", quiet=True)
    assert len(m["merged"]) == 2 and m["adapter"] is None
    assert open("merged.Modelfile").read() == "FROM ./merged.gguf\n"

    # llama.cpp's own conversion of the same weights, dequantized
    refs = {}
    for name, deltas in (("ref_base", ()), ("ref_ft", (d,))):
        dp.get(b, *deltas, out=name, dtype="fp32", quiet=True)
        subprocess.run([sys.executable, os.path.join(G.llama_cpp_dir(), "convert_hf_to_gguf.py"),
                        name, "--outtype", "f32", "--outfile", name + ".gguf"],
                       check=True, capture_output=True)
        refs[name] = _read(gguf, name + ".gguf")

    ours, kv = _read(gguf, "out.gguf")
    ref, ref_kv = refs["ref_base"]
    assert sorted(ours) == sorted(ref)
    assert kv["general.name"] == "Out"
    for k in ref_kv:
        if k not in ("general.file_type", "general.name", "general.basename", "general.finetune"):
            assert kv[k] == ref_kv[k], k
    for n in ref:
        assert ours[n].shape == ref[n].shape, n
        # the pack's decode is fp16(q·s); Q4_0 gives q·s exactly
        np.testing.assert_allclose(ours[n], ref[n], rtol=2 ** -10, atol=1e-7, err_msg=n)

    lora, akv = _read(gguf, "out.lora.gguf")
    assert akv["general.type"] == "adapter" and akv["adapter.lora.alpha"] == 0.0
    ref_ft = refs["ref_ft"][0]
    changed = [n for n in ref if not np.array_equal(ref[n], ref_ft[n])]
    assert sorted(n + ".lora_a" for n in changed) == sorted(k for k in lora if k.endswith("lora_a"))
    for n in changed:
        merged = ours[n] + lora[n + ".lora_b"] @ lora[n + ".lora_a"]
        np.testing.assert_allclose(merged, ref_ft[n], rtol=2e-3, atol=2e-3, err_msg=n)

    # the merged file: unchanged tensors identical, changed ones merged as Q8_0, which
    # keeps the change (4-bit requantizing on a group-32 base rounded most of it away)
    single, _ = _read(gguf, "merged.gguf")
    types = {t.name: t.tensor_type for t in gguf.GGUFReader("merged.gguf").tensors}
    for n in ref:
        if n in changed:
            assert types[n] == gguf.GGMLQuantizationType.Q8_0, n
            err = np.linalg.norm(single[n] - ref_ft[n])
            assert err < 0.01 * np.linalg.norm(ref_ft[n]), n
            assert err < 0.1 * np.linalg.norm(ours[n] - ref_ft[n]), n   # the change survives
        else:
            assert np.array_equal(single[n], ours[n]), n

    # merged as Q6_K where rows are a multiple of 256 (down_proj here), else Q8_0
    dp.gguf(b, d, out="m6.gguf", merge_type="q6_k", quiet=True)
    six, _ = _read(gguf, "m6.gguf")
    types6 = {t.name: t.tensor_type for t in gguf.GGUFReader("m6.gguf").tensors}
    for n in changed:
        k = ref[n].shape[1]
        assert types6[n] == (gguf.GGMLQuantizationType.Q6_K if k % 256 == 0 else
                             gguf.GGMLQuantizationType.Q8_0), n
        err = np.linalg.norm(six[n] - ref_ft[n])
        assert err < 0.03 * np.linalg.norm(ref_ft[n]), n
        assert err < 0.3 * np.linalg.norm(ours[n] - ref_ft[n]), n


def test_adapter_only_refuses_code_changes(tmp_path, monkeypatch):
    from conftest import finetune_of, make_base, save
    rng = np.random.default_rng(3)
    B = make_base(rng)
    I = finetune_of(B, rng, lr=0.2, vocab_grow=0)
    for name, t in (("B", B), ("I", I)):
        os.makedirs(tmp_path / name)
        save(tmp_path / name / "model.safetensors", t)
        (tmp_path / name / "config.json").write_text('{"model_type": "toy"}')
    monkeypatch.chdir(tmp_path)
    b = dp.base(str(tmp_path / "B"), quiet=True)
    d = dp.make(b, str(tmp_path / "I"), method="grid4", quiet=True)
    with pytest.raises(ValueError, match="adapter can't hold"):
        dp.gguf(b, d, out="x.gguf", adapter_only=True, quiet=True)
    with pytest.raises(ValueError, match="needs at least one delta"):
        dp.gguf(b, out="x.gguf", adapter_only=True, quiet=True)


def test_q8_0_in_long_rows_is_what_gguf_writes():
    gguf = pytest.importorskip("gguf")
    from deltapack import gguf_export as G
    w = (0.03 * np.random.default_rng(3).standard_normal((70, 320))).astype(np.float32)
    w[5], w[6, :32] = 0, 1e-30
    want = gguf.quants.quantize(w, gguf.GGMLQuantizationType.Q8_0)
    assert np.array_equal(G.q8_0_quantize(gguf, w), want)
