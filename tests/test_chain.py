"""Delta chains: base -> d1 -> d2, stacked unmerged layers (SPEC §4.3)."""
import json

import numpy as np
import pytest

from deltapack import methods as M
from deltapack import pack as P
from deltapack import quant as Q
from deltapack import st
from deltapack.cli import main

from conftest import finetune_of, make_base, save


@pytest.fixture
def chain(tmp_path):
    """pretrained B -> instruct I (heavy-ish) -> abliterated-like A (rank-1 edit of I)."""
    rng = np.random.default_rng(42)
    B = make_base(rng)
    I = finetune_of(B, rng, lr=0.3, vocab_grow=0)
    A = finetune_of(I, rng, lr=0.05, rank=1, vocab_grow=0)
    paths = {k: save(tmp_path / f"{k}.safetensors", v) for k, v in (("B", B), ("I", I), ("A", A))}
    P.pack_base(paths["B"], str(tmp_path / "base.mbp"))
    return tmp_path, paths, (B, I, A)


def _pack(t, parent, ft, out, method, bw):
    return P.pack_delta(parent, ft, str(t / out), method=method, base_weights=bw)


@pytest.mark.parametrize("m1", ["grid4", "lowrank", "sign1"])
def test_chain_apply_lazy_equals_files(chain, m1):
    t, p, _ = chain
    base = str(t / "base.mbp")
    _pack(t, base, p["I"], "d1.mdp", m1, p["B"])
    parent = P.open_chain(base, str(t / "d1.mdp"))
    meta = _pack(t, parent, p["A"], "d2.mdp", "lowrank", p["I"])
    # the second delta stays a small unmerged layer, never a re-shipped 4-bit tensor
    kinds = json.loads(meta["kinds"])
    assert "q4g" not in kinds and kinds.get("lowrank", 0) >= 1
    # files: base -> I.mbp -> A.mbp ; lazy: open_chain(base, d1, d2)
    P.apply_delta(base, str(t / "d1.mdp"), str(t / "I.mbp"))
    P.apply_delta(str(t / "I.mbp"), str(t / "d2.mdp"), str(t / "A.mbp"))
    full = P.Pack(str(t / "A.mbp"))
    full.verify()
    lazy = P.open_chain(base, str(t / "d1.mdp"), str(t / "d2.mdp"))
    lazy.verify()
    assert lazy.root == full.root
    for n in full.tensors:
        assert np.array_equal(lazy.tensor_f16(n), full.tensor_f16(n)), n
    if m1 == "grid4":
        assert all(e["kind"] in ("q4g", "q4g+lowrank", "raw") for e in full.tensors.values())
    else:  # two unmerged layers on one base: a stack
        stacked = [n for n, e in full.tensors.items() if e["kind"] == "q4g+stack"]
        assert stacked
        e = full.tensors[stacked[0]]
        assert [L["kind"] for L in e["layers"]] == [m1, "lowrank"]


def test_stack_materializes_as_base_plus_sum(chain):
    t, p, (B, I, A) = chain
    base = str(t / "base.mbp")
    _pack(t, base, p["I"], "d1.mdp", "lowrank", p["B"])
    _pack(t, P.open_chain(base, str(t / "d1.mdp")), p["A"], "d2.mdp", "lowrank", p["I"])
    v = P.open_chain(base, str(t / "d1.mdp"), str(t / "d2.mdp"))
    b = P.Pack(base)
    name = "layers.0.attn.q.weight"
    layers = v.layers(name)
    assert len(layers) == 2
    want = M.materialize(*b.q4g(name), b.group,
                         sum(M.decode(k, s, Q.mat(v.tensors[name]["shape"]), m) for k, s, m in layers))
    assert np.array_equal(v.tensor_f16(name), want)
    # and the chain lands close to A (both updates kept, not rounded into 4-bit)
    got = v.tensor_f32(name)
    upd_true = A[name] - B[name]
    upd_got = got - b.tensor_f32(name)
    cos = float((upd_true * upd_got).sum() / np.linalg.norm(upd_true) / np.linalg.norm(upd_got))
    assert cos > 0.95, cos


def test_chain_beats_old_fallback_in_size(chain):
    t, p, _ = chain
    base = str(t / "base.mbp")
    _pack(t, base, p["I"], "d1.mdp", "lowrank", p["B"])
    m = _pack(t, P.open_chain(base, str(t / "d1.mdp")), p["A"], "d2.mdp", "lowrank", p["I"])
    direct = _pack(t, base, p["A"], "dd.mdp", "lowrank", p["B"])
    assert (t / "d2.mdp").stat().st_size < (t / "dd.mdp").stat().st_size


def test_grid4_flattens_a_stack(chain):
    t, p, _ = chain
    base = str(t / "base.mbp")
    _pack(t, base, p["I"], "d1.mdp", "lowrank", p["B"])
    _pack(t, P.open_chain(base, str(t / "d1.mdp")), p["A"], "d2.mdp", "grid4", p["I"])
    v = P.open_chain(base, str(t / "d1.mdp"), str(t / "d2.mdp"))
    v.verify()
    assert v.tensors["layers.0.attn.q.weight"]["kind"] == "q4g"


def test_wrong_parent_is_refused(chain):
    t, p, _ = chain
    base = str(t / "base.mbp")
    _pack(t, base, p["I"], "d1.mdp", "lowrank", p["B"])
    _pack(t, P.open_chain(base, str(t / "d1.mdp")), p["A"], "d2.mdp", "lowrank", p["I"])
    with pytest.raises(P.IntegrityError):
        P.Applied(base, str(t / "d2.mdp"))            # skipping d1
    with pytest.raises(P.IntegrityError):
        P.open_chain(base, str(t / "d2.mdp"), str(t / "d1.mdp"))  # wrong order


def test_stack_depth_limit(chain, monkeypatch):
    t, p, _ = chain
    monkeypatch.setattr(P, "MAX_LAYERS", 2)
    parent = str(t / "base.mbp")
    on, prev = [], p["B"]
    for i, ft in enumerate((p["I"], p["A"])):
        _pack(t, P.open_chain(parent, *on), ft, f"d{i}.mdp", "lowrank", prev)
        on.append(str(t / f"d{i}.mdp"))
        prev = ft
    with pytest.raises(ValueError, match="flatten"):
        _pack(t, P.open_chain(parent, *on), p["I"], "d9.mdp", "lowrank", p["A"])


def test_stack_layer_order_is_hashed(chain):
    t, p, _ = chain
    base = str(t / "base.mbp")
    _pack(t, base, p["I"], "d1.mdp", "lowrank", p["B"])
    _pack(t, P.open_chain(base, str(t / "d1.mdp")), p["A"], "d2.mdp", "sign1", p["I"])
    P.write_view(P.open_chain(base, str(t / "d1.mdp"), str(t / "d2.mdp")), str(t / "A.mbp"))
    f = st.SafeFile(str(t / "A.mbp"))
    tensors = json.loads(f.metadata["tensors"])
    f.close()
    name = next(n for n, e in tensors.items() if e["kind"] == "q4g+stack")
    tensors[name]["layers"].reverse()
    st.rewrite_metadata(str(t / "A.mbp"), {"tensors": json.dumps(tensors)})
    with pytest.raises((P.IntegrityError, st.FormatError)):
        P.Pack(str(t / "A.mbp")).verify()


def test_cli_chain(chain, capsys):
    t, p, _ = chain
    base = str(t / "base.mbp")
    assert main(["pack", base, p["I"], str(t / "d1.mdp"), "--method", "auto",
                 "--base-weights", p["B"]]) in (0, None)
    assert main(["pack", base, p["A"], str(t / "d2.mdp"), "--on", str(t / "d1.mdp"),
                 "--method", "auto", "--base-weights", p["I"]]) in (0, None)
    assert main(["apply", base, str(t / "d1.mdp"), str(t / "d2.mdp"), str(t / "A.mbp")]) in (0, None)
    assert main(["verify", str(t / "A.mbp")]) in (0, None)
    assert "verified" in capsys.readouterr().out
