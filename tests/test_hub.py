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

    def list_models(self, filter, limit=50, sort=None):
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


def test_search_finds_deltas_by_fingerprint(tmp_path, fake, monkeypatch, capsys):
    rng = np.random.default_rng(10)
    B = make_base(rng)
    I = finetune_of(B, rng, lr=0.2, vocab_grow=0)
    A = finetune_of(I, rng, lr=0.05, rank=1, vocab_grow=0)
    O = finetune_of(B, rng, lr=0.1, vocab_grow=0)
    monkeypatch.chdir(tmp_path)
    b = dp.base(_model(tmp_path / "Base", B), quiet=True)
    i = dp.make(b, _model(tmp_path / "Inst", I), method="grid4", quiet=True)
    a = dp.make(b, _model(tmp_path / "Abl", A), on=(i,), method="grid4", quiet=True)
    o = dp.make(b, _model(tmp_path / "Other", O), method="grid4", quiet=True)
    other_base = dp.base(_model(tmp_path / "Unrelated", make_base(np.random.default_rng(1))),
                         quiet=True)
    for path, repo in ((b, "alice/toy"), (i, "alice/toy"), (a, "bob/abl"), (o, "carol/x"),
                       (other_base, "dan/other")):
        dp.push(path, repo, quiet=True)
    assert hub.on_tag(dp.info(b)["root"]) in fake.tags["alice/toy"]

    found = dp.search(b)
    got = [(p["ref"], p["level"]) for p in found]
    assert sorted(got) == [("alice/toy/Inst.mdp", 0), ("bob/abl/Abl.mdp", 1),
                           ("carol/x/Other.mdp", 0)]
    i_at = got.index(("alice/toy/Inst.mdp", 0))
    assert got[i_at + 1] == ("bob/abl/Abl.mdp", 1)              # listed under its parent
    # by Hub reference (root read from the card) or by root: the same
    assert dp.search("alice/toy/Base.mbp") == found
    assert dp.search(dp.info(b)["root"]) == found
    assert [p["ref"] for p in dp.search(i)] == ["bob/abl/Abl.mdp"]
    assert dp.search(other_base) == []
    # everything, no ref
    assert {p["ref"] for p in dp.search()} >= {"alice/toy/Base.mbp", "dan/other/Unrelated.mbp"}

    assert cli.main(["search", b]) == 0
    out = capsys.readouterr().out
    assert "alice/toy/Inst.mdp" in out and "    bob/abl/Abl.mdp" in out
    assert "deltapack pull alice/toy/Inst.mdp" in out
