"""push / pull against an in-memory stand-in for the Hugging Face Hub."""
import os
import types

import numpy as np
import pytest

import deltapack as dp
from deltapack import cli, hub

from conftest import finetune_of, make_base, save


class FakeHub:
    """Downloads land in the Hugging Face cache layout under `root`, so lookups among
    downloaded packs (and offline use) see them."""
    def __init__(self, root):
        self.root, self.files, self.tags = root, {}, {}
        self.online, self.licenses, self.user = True, {}, "me"

    def list_repo_files(self, repo):
        if not self.online:
            raise ConnectionError("offline")
        if repo not in self.files:
            raise type("RepositoryNotFoundError", (Exception,), {})(repo)
        return sorted(self.files[repo])

    def model_info(self, repo):
        return types.SimpleNamespace(card_data={"license": self.licenses[repo]}
                                     if repo in self.licenses else None)

    def whoami(self):
        return {"name": self.user}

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
        p = os.path.join(self.root, "models--" + repo.replace("/", "--"), "snapshots", "main",
                         filename)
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
    monkeypatch.setattr(hub, "_cache_dir", lambda: h.root)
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
    monkeypatch.chdir(tmp_path / "Base")            # not where the base pack is
    with pytest.raises(ValueError, match="is not on this computer or on Hugging Face"):
        dp.pull("carol/only-delta/FT.mdp", quiet=True)
    monkeypatch.chdir(tmp_path)                     # found next to us, no download needed
    assert [os.path.basename(p) for p in dp.pull("carol/only-delta", quiet=True)] == \
        ["Base.mbp", "FT.mdp"]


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
    assert "deltapack chat alice/toy/Inst.mdp" in out


def _three(tmp_path, monkeypatch, seed=4):
    """base -> instruct -> abliterated, made in tmp_path/work."""
    rng = np.random.default_rng(seed)
    B = make_base(rng)
    I = finetune_of(B, rng, lr=0.2, vocab_grow=0)
    A = finetune_of(I, rng, lr=0.05, rank=1, vocab_grow=0)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    b = dp.base(_model(work / "Base", B), quiet=True)
    i = dp.make(b, _model(work / "Inst", I), method="grid4", quiet=True)
    a = dp.make(b, _model(work / "Abl", A), on=(i,), method="grid4", quiet=True)
    return [str(work / x) for x in (b, i, a)]


def test_a_delta_alone_finds_its_base(tmp_path, fake, monkeypatch, capsys):
    b, i, a = _three(tmp_path, monkeypatch)
    want = dp.open(b, i, a, quiet=True).root
    # on this computer: next to the delta, or in the current folder
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert dp.open(a, quiet=True).root == want
    assert dp.open(i, a, quiet=True).root == want
    # from the Hub, by repo name, in a fresh folder with nothing local
    dp.push(b, "alice/base", quiet=True)
    dp.push(i, "alice/inst", quiet=True)
    dp.push(a, "bob/abl", quiet=True)
    for f in (b, i, a):
        os.remove(f)
    assert dp.open("bob/abl", quiet=True).root == want
    assert dp.info("bob/abl")["kind"] == "delta pack"
    # offline: the same name works from the download cache
    fake.online = False
    assert dp.open("bob/abl", quiet=True).root == want
    listed = {p["ref"]: p["kind"] for p in dp.packs(str(elsewhere))}
    assert listed == {"alice/base/Base.mbp": "base pack", "alice/inst/Inst.mdp": "delta pack",
                      "bob/abl/Abl.mdp": "delta pack"}
    assert cli.main(["list", str(elsewhere)]) == 0
    assert "downloaded from Hugging Face:" in capsys.readouterr().out
    with pytest.raises(ValueError, match="can't reach Hugging Face"):
        dp.open("nobody/here", quiet=True)


def test_repo_names_pick_the_one_delta(tmp_path, fake, monkeypatch):
    b, i, a = _three(tmp_path, monkeypatch, seed=6)
    dp.push(b, "alice/toy", quiet=True)
    dp.push(i, "alice/toy", quiet=True)
    assert hub.fetch("alice/toy")[0].endswith("Inst.mdp")       # the delta, not the base
    dp.push(a, "alice/toy", quiet=True)
    with pytest.raises(ValueError, match="holds 2 packs; name one: alice/toy/Abl.mdp"):
        hub.fetch("alice/toy")
    fake.files["alice/model"] = {"model.safetensors": b"", "config.json": b"{}"}
    with pytest.raises(ValueError, match="deltapack base alice/model"):
        hub.fetch("alice/model")
    with pytest.raises(ValueError, match="no such file"):
        hub.fetch("missing/thing.mdp")


def test_card_says_how_to_use_and_whose_weights(tmp_path, fake, monkeypatch):
    b, i, a = _three(tmp_path, monkeypatch, seed=8)
    # packs made from Hub names record them; the card links and credits them
    real = dp.api.info
    names = {"Base.mbp": "acme/Base-7B", "Abl.mdp": "acme/Base-7B-abl"}
    monkeypatch.setattr(dp.api, "info", lambda p: dict(
        real(p), model=names.get(os.path.basename(p), real(p)["model"])))
    fake.licenses = {"acme/Base-7B": "apache-2.0", "acme/Base-7B-abl": "apache-2.0"}
    fake.user = "dana"
    assert dp.push(a, quiet=True) == "dana/Abl-deltapack/Abl.mdp"
    card = fake.files["dana/Abl-deltapack"]["README.md"].decode()
    assert "license: apache-2.0" in card and "base_model_relation: quantized" in card
    assert "- acme/Base-7B-abl" in card
    assert "deltapack chat dana/Abl-deltapack " in card
    assert "The weights are those of `acme/Base-7B-abl`, under its license (apache-2.0)" in card
    dp.push(b, "dana/base", quiet=True)
    card = fake.files["dana/base"]["README.md"].decode()
    assert "4-bit [deltapack](https://github.com/elgntl/deltapack) base pack of `acme/Base-7B`" in card


def test_card_of_a_delta_made_from_a_gguf_file(tmp_path, fake, monkeypatch):
    """The model to credit is the repo the file is in."""
    _, _, a = _three(tmp_path, monkeypatch, seed=9)
    real = dp.api.info
    monkeypatch.setattr(dp.api, "info", lambda p: dict(real(p), model="q/M-GGUF/M.Q8_0.gguf"))
    fake.licenses = {"q/M-GGUF": "mit"}
    dp.push(a, quiet=True)
    card = fake.files["me/Abl-deltapack"]["README.md"].decode()
    assert "- q/M-GGUF\n" in card and "license: mit" in card
    assert "The weights are those of `q/M-GGUF`, under its license (mit)" in card
    assert "`q/M-GGUF/M.Q8_0.gguf`" in card      # and which file it was
