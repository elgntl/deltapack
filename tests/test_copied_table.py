"""A fine-tune saved with its output table twice stores it once (SPEC §3.3, v1.12)."""
import json
import os

import numpy as np
import pytest

import deltapack as dp
from deltapack import combine
from deltapack import pack as P
from deltapack import st

from conftest import bf16

EMB, HEAD, UP = "model.embed_tokens.weight", "lm_head.weight", "model.layers.0.mlp.up_proj.weight"


def model(path, tensors, tie=False):
    os.makedirs(path)
    st.write(str(path / "model.safetensors"), {k: bf16(v) for k, v in tensors.items()})
    (path / "config.json").write_text(json.dumps(
        {"architectures": ["Qwen2ForCausalLM"], "tie_word_embeddings": tie}))
    return str(path)


def noise(rng, shape, scale=0.02):
    return rng.standard_normal(shape).astype(np.float32) * np.float32(scale)


@pytest.fixture
def tied(tmp_path):
    """A base with one table for input and output, its pack, and a changed table."""
    rng = np.random.default_rng(0)
    B = {EMB: noise(rng, (96, 64)), UP: noise(rng, (128, 64)), "model.norm.weight": np.ones(64, np.float32)}
    folder = model(tmp_path / "B", B, tie=True)
    P.pack_base(folder, str(tmp_path / "b.mbp"))
    return str(tmp_path / "b.mbp"), folder, B, B[EMB] + noise(rng, (96, 64), 0.004)


def tensors(path):
    return json.loads(st.SafeFile(path).metadata["tensors"])


def stored(path, name):
    f = st.SafeFile(path)
    return sum(len(f.get_bytes(n)) for n in f.entries if n.startswith(name + "::"))


def make(tied, tmp_path, name, change, **kw):
    base, src, B, _ = tied
    out = str(tmp_path / f"{name}.mdp")
    P.pack_delta(base, model(tmp_path / name, {**B, **change}), out, base_weights=src, **kw)
    return out


@pytest.mark.parametrize("method", ["grid4", "auto", "auto-v2", "full"])
def test_the_table_is_stored_once(tied, tmp_path, method):
    base, _, _, new = tied
    d = make(tied, tmp_path, "ft", {EMB: new, HEAD: new}, method=method)
    one = make(tied, tmp_path, "tied-ft", {EMB: new}, method=method)
    m = tensors(d)
    assert m[HEAD]["kind"] == "copy" and m[HEAD]["of"] == EMB
    assert stored(d, HEAD) == 0 and stored(d, EMB) == stored(one, EMB) > 0
    P.verify_delta(d)
    v = P.Applied(base, d)
    v.verify()
    assert v.tensors[HEAD]["kind"] == "q8g"
    assert np.array_equal(v.tensor_f16(HEAD), v.tensor_f16(EMB))
    assert np.abs(v.tensor_f32(HEAD) - new).max() < np.abs(new).max() / 50


def test_an_unchanged_table_costs_nothing(tied, tmp_path):
    base, _, B, _ = tied
    d = make(tied, tmp_path, "ft", {HEAD: B[EMB]}, method="auto")
    m = tensors(d)
    assert (m[EMB]["kind"], m[HEAD]["kind"]) == ("same", "copy")
    v = P.Applied(base, d)
    v.verify()
    assert np.array_equal(v.tensor_f16(HEAD), P.Pack(base).tensor_f16(EMB))


@pytest.mark.parametrize("kw, grown, changed", [
    (dict(method="auto"), "q8g", "grid8"), (dict(method="auto-v2"), "append_rows", "replace_rows"),
    (dict(optimize="quality"), "raw", "raw")])
def test_grown_and_partly_changed_tables_are_stored_once(tied, tmp_path, kw, grown, changed):
    base, _, B, new = tied
    few = B[EMB].copy()
    few[3:5] = new[3:5]
    for name, table, kind in (("grown", np.concatenate([B[EMB], new[:8] * 2]), grown),
                              ("few", few, changed)):
        d = make(tied, tmp_path, name, {EMB: table, HEAD: table}, **kw)
        m = tensors(d)
        assert (m[EMB]["kind"], m[HEAD]["kind"]) == (kind, "copy")
        P.verify_delta(d)
        v = P.Applied(base, d)
        v.verify()
        assert np.array_equal(v.tensor_f32(HEAD), v.tensor_f32(EMB))
        assert np.abs(v.tensor_f32(HEAD) - table).max() < 0.004


def test_applied_and_exported_models_have_both_tables(tied, tmp_path):
    base, _, _, new = tied
    d = make(tied, tmp_path, "ft", {EMB: new, HEAD: new})
    v = P.Applied(base, d)
    P.apply_delta(base, d, str(tmp_path / "ft.mbp"))
    whole = P.Pack(str(tmp_path / "ft.mbp"))
    whole.verify()
    assert whole.root == v.root and whole.tensors[HEAD]["kind"] == "q8g"
    out = dp.get(base, d, out=str(tmp_path / "folder"), quiet=True)
    f = st.open_model(out)
    assert f[HEAD].get_bytes(HEAD) == f[EMB].get_bytes(EMB)


def test_tables_that_differ_are_both_stored(tied, tmp_path):
    other = tied[3].copy()
    other[5, 7] += 0.01
    d = make(tied, tmp_path, "ft", {EMB: tied[3], HEAD: other})
    assert tensors(d)[HEAD]["kind"] == "q8g"
    P.Applied(tied[0], d).verify()


def test_a_4_bit_input_table_is_not_used_as_the_output(tied, tmp_path):
    _, src, B, new = tied
    base = str(tmp_path / "b4.mbp")
    P.pack_base(src, base, output_bits=4)
    d = str(tmp_path / "ft.mdp")
    P.pack_delta(base, model(tmp_path / "ft", {**B, EMB: new, HEAD: new}), d)
    assert tensors(d)[HEAD]["kind"] != "copy"
    P.Applied(base, d).verify()


@pytest.mark.parametrize("limits", [dict(optimize="quality"), dict(max_error=0.02),
                                    dict(target_size=16000)])
def test_with_size_and_error_limits(tied, tmp_path, limits):
    base, _, _, new = tied
    d = make(tied, tmp_path, "ft", {EMB: new, HEAD: new}, **limits)
    assert tensors(d)[HEAD]["kind"] == "copy"
    P.verify_delta(d)
    v = P.Applied(base, d)
    v.verify()
    assert np.array_equal(v.tensor_f32(HEAD), v.tensor_f32(EMB))
    if "target_size" in limits:
        assert os.path.getsize(d) <= limits["target_size"]


def test_chains(tied, tmp_path):
    base, src, B, new = tied
    first = make(tied, tmp_path, "ft", {EMB: new, HEAD: new})
    both, only = new * 1.1, new * 0.9
    for name, change, want in (("both", {EMB: both, HEAD: both}, "copy"),
                               ("input", {EMB: only, HEAD: new}, "same")):
        d = str(tmp_path / f"{name}.mdp")
        P.pack_delta(P.Applied(base, first), model(tmp_path / name, {**B, **change}), d,
                     base_weights=str(tmp_path / "ft"))
        assert tensors(d)[HEAD]["kind"] == want, name
        v = P.open_chain(base, first, d)
        v.verify()
        assert np.abs(v.tensor_f32(HEAD) - change[HEAD]).max() < 0.002


def merged(tied, tmp_path, *deltas, **kw):
    # A new file each time: Windows can't replace one that is still open.
    out = str(tmp_path / f"merged{len(list(tmp_path.glob('merged*')))}.mdp")
    combine.merge(tied[0], list(deltas), out, **kw)
    v = P.Applied(tied[0], out)
    v.verify()
    P.verify_delta(out)
    return tensors(out), v


def test_merging(tied, tmp_path):
    base, _, B, new = tied
    d = make(tied, tmp_path, "ft", {EMB: new, HEAD: new})
    layer = make(tied, tmp_path, "layer", {UP: B[UP] * 1.3})
    m, v = merged(tied, tmp_path, d, layer)
    assert m[HEAD]["kind"] == "copy" and stored(str(tmp_path / "merged0.mdp"), HEAD) == 0
    assert np.array_equal(v.tensor_f16(HEAD), P.Applied(base, d).tensor_f16(HEAD))
    # The base shares one table, so a delta that changes it changes the output too.
    more = make(tied, tmp_path, "more", {EMB: B[EMB] * 1.2})
    also = make(tied, tmp_path, "also", {EMB: B[EMB] * 1.2, HEAD: B[EMB] * 1.2})
    for other in (more, also):
        m, v = merged(tied, tmp_path, d, other)
        assert m[HEAD]["kind"] == "copy"
        assert np.array_equal(v.tensor_f16(HEAD), v.tensor_f16(EMB))
        assert np.abs(v.tensor_f32(HEAD) - (new + 0.2 * B[EMB])).max() < 0.002


def test_strength(tied, tmp_path):
    base, _, B, new = tied
    d = make(tied, tmp_path, "ft", {EMB: new, HEAD: new})
    half = B[EMB] + 0.5 * (new - B[EMB])
    s = combine.Scaled(P.Applied(base, d), 0.5)
    m, v = merged(tied, tmp_path, d, strengths=[0.5])
    assert m[HEAD]["kind"] == "copy"
    for view in (s, v):
        assert np.array_equal(view.tensor_f32(HEAD), view.tensor_f32(EMB))
        assert np.abs(view.tensor_f32(HEAD) - half).max() < 0.002
    assert HEAD not in s.unscaled


def test_merging_in_a_chain_where_the_tables_part(tied, tmp_path):
    """One delta moves both tables, the other only the input table."""
    base, _, B, new = tied
    first = make(tied, tmp_path, "ft", {EMB: new, HEAD: new})
    parent, out = P.Applied(base, first), []
    for name, change in (("both", {EMB: new * 1.1, HEAD: new * 1.1}), ("input", {EMB: new * 1.2, HEAD: new})):
        out.append(str(tmp_path / f"{name}.mdp"))
        P.pack_delta(parent, model(tmp_path / name, {**B, **change}), out[-1],
                     base_weights=str(tmp_path / "ft"))
    combine.merge(parent, out, str(tmp_path / "merged.mdp"))
    v = P.open_chain(base, first, str(tmp_path / "merged.mdp"))
    v.verify()
    assert np.abs(v.tensor_f32(HEAD) - new * 1.1).max() < 0.002
    assert np.abs(v.tensor_f32(EMB) - new * 1.3).max() < 0.002


@pytest.mark.parametrize("change", [
    {"of": "nothing.weight"}, {"of": HEAD}, {"of": UP}, {"of": 3}, {"of": None}, {"shape": [64, 96]},
    {"sha256_out": "0" * 64}])
def test_damaged_copies_are_refused(tied, tmp_path, change):
    d = make(tied, tmp_path, "ft", {EMB: tied[3], HEAD: tied[3]})
    m = tensors(d)
    m[HEAD].update(change)
    st.rewrite_metadata(d, {"tensors": json.dumps(m)})
    with pytest.raises((st.FormatError, P.IntegrityError)):
        P.Applied(tied[0], d).verify()
    with pytest.raises((st.FormatError, P.IntegrityError)):
        P.verify_delta(d)


def test_copies_of_copies_are_refused(tied, tmp_path):
    d = make(tied, tmp_path, "ft", {EMB: tied[3], HEAD: tied[3]})
    m = tensors(d)
    m["second.weight"] = dict(m[HEAD], of=HEAD)
    st.rewrite_metadata(d, {"tensors": json.dumps(m)})
    for check in (lambda: P.Applied(tied[0], d), lambda: P.verify_delta(d)):
        with pytest.raises(st.FormatError):
            check()
