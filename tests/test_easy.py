"""The everyday commands: base, make, get, info (SPEC-independent UX layer)."""
import json
import os

import numpy as np
import pytest

import deltapack as dp
from deltapack import cli
from deltapack import pack as P
from deltapack import st

from conftest import finetune_of, make_base, save


def _model_dir(path, tensors, extra=None):
    os.makedirs(path)
    save(path / "model.safetensors", tensors)
    (path / "config.json").write_text('{"model_type": "toy"}')
    (path / "tokenizer.json").write_text('{"v": 1}')
    for k, v in (extra or {}).items():
        (path / k).write_text(v)
    return str(path)


@pytest.fixture
def models(tmp_path):
    rng = np.random.default_rng(5)
    B = make_base(rng)
    I = finetune_of(B, rng, lr=0.2, vocab_grow=0)
    A = finetune_of(I, rng, lr=0.05, rank=1, vocab_grow=0)
    return (tmp_path, _model_dir(tmp_path / "Base", B), _model_dir(tmp_path / "Inst", I),
            _model_dir(tmp_path / "Abl", A, {"tokenizer_config.json": '{"chat_template": "x"}'}))


def test_cli_everyday_flow(models, capsys, monkeypatch):
    t, b, i, a = models
    monkeypatch.chdir(t)
    assert cli.main(["base", b, "-q"]) == 0
    assert os.path.exists("Base.mbp")
    # the base pack records only the folder name, never a full local path
    assert P.Pack("Base.mbp").meta["source"] == "Base"
    assert cli.main(["make", "Base.mbp", i, "--base-weights", b, "-q"]) == 0
    assert cli.main(["make", "Base.mbp", a, "--on", "Inst.mdp", "--base-weights", i, "-q"]) == 0
    assert json.loads(st.SafeFile("Abl.mdp").metadata["kinds"])
    assert cli.main(["get", "Base.mbp", "Inst.mdp", "Abl.mdp", "-o", "out", "-q"]) == 0
    v = P.open_chain("Base.mbp", "Inst.mdp", "Abl.mdp")
    got = st.open_model("out")
    for n in v.tensors:
        assert np.array_equal(st.to_f32(got[n].get(n)), v.tensor_f32(n)), n
    assert open("out/tokenizer_config.json").read() == '{"chat_template": "x"}'
    assert cli.main(["get", "Base.mbp", "Inst.mdp", "-o", "inst.mbp", "-q"]) == 0
    P.Pack("inst.mbp").verify()
    capsys.readouterr()
    assert cli.main(["info", "Abl.mdp"]) == 0
    out = capsys.readouterr().out
    assert "delta pack" in out and "goes on: Inst" in out and "tokenizer_config.json (new)" in out


def test_make_without_base_weights_falls_back_to_grid4(models, capsys, monkeypatch):
    t, b, i, _ = models
    os.makedirs(t / "elsewhere")
    monkeypatch.chdir(t / "elsewhere")
    dp.base(b, quiet=True)
    dp.make("Base.mbp", i, "x.mdp", quiet=True)  # folder "Base" is not here: grid4
    assert st.SafeFile("x.mdp").metadata["method"] == "grid4"
    with pytest.raises(ValueError, match="needs the original weights"):
        dp.make("Base.mbp", i, "y.mdp", method="lowrank", quiet=True)


def test_friendly_errors(models, capsys, monkeypatch):
    t, b, i, a = models
    monkeypatch.chdir(t)
    dp.base(b, quiet=True)
    dp.make("Base.mbp", i, quiet=True, base_weights=b)
    dp.make("Base.mbp", a, quiet=True, on=("Inst.mdp",), base_weights=i)
    capsys.readouterr()
    assert cli.main(["get", "Base.mbp", "Abl.mdp", "-o", "o"]) == 1   # skipped Inst
    err = capsys.readouterr().err
    assert "made for a different base" in err and "Traceback" not in err
    assert cli.main(["info", "nope.mdp"]) == 1
    assert "no such file" in capsys.readouterr().err
    os.makedirs("full"); open("full/x", "w").close()
    assert cli.main(["get", "Base.mbp", "-o", "full"]) == 1
    assert "not empty" in capsys.readouterr().err


def test_export_shards(models, tmp_path):
    from deltapack.hfout import export_folder
    t, b, _, _ = models
    dp.base(b, str(t / "b.mbp"), quiet=True)
    info = export_folder(P.Pack(str(t / "b.mbp")), str(t / "sh"), shard_bytes=20_000)
    assert info["shards"] > 1
    idx = json.load(open(t / "sh" / "model.safetensors.index.json"))
    assert set(idx["weight_map"]) == set(P.Pack(str(t / "b.mbp")).tensors)
    assert len(st.open_model(str(t / "sh"))) == len(idx["weight_map"])


def test_bf16_rounding():
    from deltapack.hfout import f32_to_bf16
    x = np.array([1.0, 1.00390625, 1.01171875, -2.5, 3.0e-3], np.float32)
    b = f32_to_bf16(x)
    back = (b.astype(np.uint32) << 16).view(np.float32)
    assert np.all(np.abs(back - x) <= np.abs(x) * 2**-8)
    assert back[1] == 1.0  # ties to even
