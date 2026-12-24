"""The Colab notebooks: in step with their generator, and the token cell's behaviour."""
import glob
import json
import os
import runpy
import sys
import types

import pytest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks")
NOTEBOOKS = sorted(glob.glob(os.path.join(HERE, "*.ipynb")))
TOKEN_TITLE = "# @title Hugging Face token (optional)"


def _cells(path):
    with open(path, encoding="utf-8") as f:
        return [(c["cell_type"], "".join(c["source"])) for c in json.load(f)["cells"]]


def _token_cell():
    return next(src for _, src in _cells(NOTEBOOKS[0]) if src.startswith(TOKEN_TITLE))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=os.path.basename)
def test_every_notebook(path):
    code = [src for kind, src in _cells(path) if kind == "code"]
    for src in code:
        compile(src, path, "exec")
    assert code[0].startswith("# @title Install deltapack")
    assert code[1].startswith(TOKEN_TITLE)       # before anything is downloaded
    assert not any("hf_" in src.replace("hf_repo", "").replace("hf_hub", "") for src in code)


def test_notebooks_match_their_generator():
    pytest.importorskip("nbformat")
    made = {}
    g = runpy.run_path(os.path.join(HERE, "make_notebooks.py"))
    for name, var in (("quickstart", "QUICKSTART"), ("lora_adapter", "LORA"), ("gguf", "GGUF"),
                      ("from_gguf", "FROM_GGUF"), ("gpu_check", "GPU")):
        made[name + ".ipynb"] = [(c.cell_type, c.source) for c in g[var]]
    assert made == {os.path.basename(p): _cells(p) for p in NOTEBOOKS}


@pytest.fixture
def colab(monkeypatch):
    """A stand-in for Colab's secrets, the hidden box and Hugging Face's sign-in."""
    s = types.SimpleNamespace(secret=None, typed="", good={"secret-token", "typed-token"},
                              asked=0, status=401)

    class NoSecret(Exception):
        pass

    def get(name):
        assert name == "HF_TOKEN"
        if s.secret is None:
            raise NoSecret(name)
        return s.secret

    class HfApi:
        def whoami(self, token):
            if token in s.good:
                return {"name": "ann"}
            e = Exception("refused")
            e.response = types.SimpleNamespace(status_code=s.status)
            raise e

    def getpass(prompt):
        s.asked += 1
        return s.typed

    module = lambda name, **kw: monkeypatch.setitem(
        sys.modules, name, types.SimpleNamespace(__name__=name, **kw))
    userdata = types.SimpleNamespace(get=get)
    module("google.colab", userdata=userdata)
    module("google", colab=sys.modules["google.colab"])
    module("huggingface_hub", HfApi=HfApi)
    module("getpass", getpass=getpass)
    monkeypatch.setenv("HF_TOKEN", "x")          # so that it is put back after the test
    monkeypatch.delenv("HF_TOKEN")

    def run(paste=False):
        src = _token_cell()
        assert src.count("paste_a_token = False") == 1
        ns = {}
        exec(src.replace("paste_a_token = False", f"paste_a_token = {paste}"), ns)
        return ns
    s.run = run
    return s


def test_the_secret_is_used_without_asking(colab, capsys):
    colab.secret = " secret-token\n"
    ns = colab.run()
    assert os.environ["HF_TOKEN"] == "secret-token" and colab.asked == 0
    out = capsys.readouterr().out
    assert "as ann" in out and "secret-token" not in out
    assert "secret-token" not in repr(ns)        # nor left in the notebook's variables


def test_run_all_never_waits_for_a_token(colab, capsys):
    colab.run()
    assert "HF_TOKEN" not in os.environ and colab.asked == 0
    assert "fine for public models" in capsys.readouterr().out


def test_a_pasted_token(colab, capsys):
    colab.secret, colab.typed = "secret-token", "typed-token"
    colab.run(paste=True)
    assert os.environ["HF_TOKEN"] == "typed-token"
    assert "typed-token" not in capsys.readouterr().out


def test_a_bad_token_is_dropped(colab, capsys):
    """With a token it doesn't know, Hugging Face refuses public models as well."""
    colab.secret = "old-token"
    colab.run()
    assert "HF_TOKEN" not in os.environ
    assert "doesn't know this token" in capsys.readouterr().out
    colab.status = 503                           # could not check: keep it
    colab.run()
    assert os.environ["HF_TOKEN"] == "old-token"


def test_sharing_asks_only_if_there_is_no_token(colab):
    ns = colab.run()
    share = next(src for _, src in _cells(os.path.join(HERE, "quickstart.ipynb"))
                 if src.startswith("# @title Share on Hugging Face"))
    share = share.replace("share = False", "share = True")
    pushed = []
    ns.update(base="b.mbp", delta="d.mdp",
              dp=types.SimpleNamespace(push=lambda p, repo: pushed.append((p, repo))))
    exec(share, ns)                              # Enter without a token: nothing is sent
    assert colab.asked == 1 and pushed == []
    colab.typed = "typed-token"
    exec(share, ns)
    exec(share, ns)
    assert colab.asked == 2 and pushed == [("b.mbp", None), ("d.mdp", None)] * 2
