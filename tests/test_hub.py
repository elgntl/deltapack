"""push / pull against an in-memory stand-in for the Hugging Face Hub."""
import os
import types

import numpy as np
import pytest

import deltapack as dp
from deltapack import cli, hub

from conftest import finetune_of, make_base, save


class FakeHub:
    def __init__(self, root):
        self.root, self.files, self.tags = root, {}, {}

    # HfApi
    def create_repo(self, repo, private=False, exist_ok=False):
        self.files.setdefault(repo, {})

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message=""):
        data = path_or_fileobj if isinstance(path_or_fileobj, bytes) else \
            open(path_or_fileobj, "rb").read()
        self.files[repo_id][path_in_repo] = data
        if path_in_repo == "README.md":
            head = data.decode().split("---")[1]
            self.tags[repo_id] = [l[2:].strip().strip('"') for l in head.splitlines()
                                  if l.startswith("- ")]

    def list_models(self, filter, limit=50):
        return [types.SimpleNamespace(id=r) for r, t in self.tags.items() if filter in t]

    # hf_hub_download
    def download(self, repo, filename):
        if filename not in self.files.get(repo, {}):
            raise FileNotFoundError(f"{repo}/{filename}")
        p = os.path.join(self.root, repo.replace("/", "__"), filename)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(self.files[repo][filename])
        return p


@pytest.fixture
def fake(tmp_path, monkeypatch):
    h = FakeHub(str(tmp_path / "hubcache"))
    monkeypatch.setattr(hub, "_api", lambda: h)
    monkeypatch.setattr(hub, "_download", h.download)
    monkeypatch.setattr(hub, "pack", lambda ref, log=None: ref if os.path.exists(ref) else
                        h.download(ref.rsplit("/", 1)[0], ref.rsplit("/", 1)[1]))
    return h


def _model(path, tensors):
    os.makedirs(path)
    save(path / "model.safetensors", tensors)
    (path / "config.json").write_text('{"model_type": "toy"}')
    return str(path)


def test_push_pull_chain_across_repos(tmp_path, fake, monkeypatch, capsys):
    rng = np.random.default_rng(9)
    B = make_base(rng)
    I = finetune_of(B, rng, lr=0.2, vocab_grow=0)
    A = finetune_of(I, rng, lr=0.05, rank=1, vocab_grow=0)
    monkeypatch.chdir(tmp_path)
    b = dp.base(_model(tmp_path / "Base", B), quiet=True)
    i = dp.make(b, _model(tmp_path / "Inst", I), method="grid4", quiet=True)
    a = dp.make(b, _model(tmp_path / "Abl", A), on=(i,), method="grid4", quiet=True)

    # base and the instruct delta in one repo, the second delta in someone else's
    assert dp.push(b, "alice/toy", quiet=True) == "alice/toy/Base.mbp"
    dp.push(i, "alice/toy", quiet=True)
    dp.push(a, "bob/abl", quiet=True)

    card = fake.files["alice/toy"]["README.md"].decode()
    assert "`Base.mbp`" in card and "`Inst.mdp`" in card
    assert hub.root_tag(dp.info(b)["root"]) in fake.tags["alice/toy"]
    assert hub._card_packs(card)["Inst.mdp"]["needs_root"] == dp.info(b)["root"]

    paths = dp.pull("bob/abl/Abl.mdp", quiet=True)
    assert [os.path.basename(p) for p in paths] == ["Base.mbp", "Inst.mdp", "Abl.mdp"]
    want = dp.open(b, i, a, quiet=True)
    assert dp.open(*paths, quiet=True).root == want.root

    assert cli.main(["pull", "bob/abl/Abl.mdp"]) == 0
    assert "deltapack chat " in capsys.readouterr().out

    # a card the user wrote keeps its text; pushing again does not duplicate rows
    fake.files["bob/abl"]["README.md"] = b"---\ntags:\n- mine\nlicense: mit\n---\n\nMy notes.\n"
    dp.push(a, "bob/abl", quiet=True)
    dp.push(a, "bob/abl", quiet=True)
    card = fake.files["bob/abl"]["README.md"].decode()
    assert "My notes." in card and "license: mit" in card and "- mine" in card
    assert card.count("| `Abl.mdp` |") == 1 and card.count("deltapack:packs") == 1


def test_pull_reports_missing_base(tmp_path, fake, monkeypatch):
    rng = np.random.default_rng(2)
    B = make_base(rng)
    monkeypatch.chdir(tmp_path)
    b = dp.base(_model(tmp_path / "Base", B), quiet=True)
    d = dp.make(b, _model(tmp_path / "FT", finetune_of(B, rng, vocab_grow=0)),
                method="grid4", quiet=True)
    dp.push(d, "carol/only-delta", quiet=True)
    with pytest.raises(ValueError, match="no pack on Hugging Face makes root"):
        dp.pull("carol/only-delta/FT.mdp", quiet=True)


def test_push_rejects_bad_repo_name(tmp_path):
    with pytest.raises(ValueError, match="not a Hugging Face repo name"):
        dp.push(__file__, "no-slash", quiet=True)
