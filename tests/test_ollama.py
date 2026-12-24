"""`deltapack ollama` against a stand-in for the ollama program (the GGUF export
itself is tested in test_gguf.py)."""
import json
import os
import sys
import types

import numpy as np
import pytest

import deltapack as dp
from deltapack import api, cli, to_ollama

from conftest import finetune_of, make_base, save

FAKE = r'''
import json, os, sys
log = os.environ["FAKE_OLLAMA_LOG"]
if sys.argv[1] == "list":
    if os.environ.get("FAKE_OLLAMA_DOWN"):
        print("Error: could not connect to ollama app, is it running?", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)
assert sys.argv[1] == "create" and sys.argv[3] == "-f"
mf = open(sys.argv[4]).read()
gguf = mf.split("FROM ", 1)[1].strip()
assert os.path.isfile(gguf), gguf
with open(log, "a") as f:
    f.write(json.dumps({"name": sys.argv[2], "from": gguf, "bytes": os.path.getsize(gguf),
                        "cwd": os.getcwd()}) + "\n")
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_ollama.py"
    script.write_text(FAKE)
    log = tmp_path / "ollama.log"
    monkeypatch.setenv("FAKE_OLLAMA_LOG", str(log))
    monkeypatch.setattr(to_ollama, "binary", lambda: [sys.executable, str(script)])

    def gguf(*packs, out, strength=None, merge_type="q8_0", llama_cpp=None, quiet=False,
             hints=True):
        v = dp.open(*packs, quiet=True, strength=strength)
        with open(out, "wb") as f:
            f.write(v.root.encode())
        mf = out[:-5] + ".Modelfile"
        with open(mf, "w") as f:
            f.write(f"FROM ./{os.path.basename(out)}\n")
        return {"main": out, "adapter": None, "merged": [], "modelfile": mf}
    monkeypatch.setattr(api, "gguf", gguf)
    return lambda: [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def _packs(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    B = make_base(rng)
    F = finetune_of(B, rng, vocab_grow=0)
    monkeypatch.chdir(tmp_path)
    for name, t in (("Base", B), ("My-Fine.Tune", F)):
        os.makedirs(tmp_path / name)
        save(tmp_path / name / "model.safetensors", t)
        (tmp_path / name / "config.json").write_text('{"model_type": "toy"}')
    b = dp.base(str(tmp_path / "Base"), quiet=True)
    d = dp.make(b, str(tmp_path / "My-Fine.Tune"), method="grid4", quiet=True)
    return b, d


def test_ollama_adds_the_model_and_cleans_up(tmp_path, fake, monkeypatch, capsys):
    b, d = _packs(tmp_path, monkeypatch)
    assert dp.ollama(d, quiet=True) == "my-fine.tune"          # base found by itself
    rec = fake()[-1]
    assert rec["name"] == "my-fine.tune" and rec["bytes"] == 64
    assert not os.path.exists(rec["cwd"])                       # the GGUF file is gone
    assert dp.ollama(b, d, strength=0.5, quiet=True) == "my-fine.tune:strength-0.5"
    keep = tmp_path / "kept"
    assert cli.main(["ollama", d, "--name", "mine:v1", "--keep", str(keep)]) == 0
    assert fake()[-1]["name"] == "mine:v1"
    assert sorted(os.listdir(keep)) == ["mine-v1.Modelfile", "mine-v1.gguf"]
    assert "ready: ollama run mine:v1" in capsys.readouterr().err
    with pytest.raises(ValueError, match="isn't a valid Ollama model name"):
        dp.ollama(d, name="bad name!", quiet=True)


def test_ollama_explains_what_is_missing(tmp_path, fake, monkeypatch):
    b, d = _packs(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_OLLAMA_DOWN", "1")
    with pytest.raises(ValueError, match="installed but not answering.*ollama serve"):
        dp.ollama(d, quiet=True)
    assert fake() == []                                          # nothing exported
    monkeypatch.undo()
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("DELTAPACK_OLLAMA", raising=False)
    with pytest.raises(ValueError, match="Ollama isn't installed.*ollama.com/download"):
        to_ollama.binary()


def test_name_of_a_model_made_from_a_gguf_file():
    view = lambda ref: types.SimpleNamespace(meta={"target_id": ref})
    assert to_ollama.default_name(view("q/M-GGUF/M-7B.Q8_0.gguf")) == "m-7b.q8_0"
    assert to_ollama.default_name(view("M-Q4_K_M-00001-of-00002.gguf"), 0.5) == \
        "m-q4_k_m:strength-0.5"
