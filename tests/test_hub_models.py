"""Models and GGUF files by their Hugging Face name, against a stand-in for the Hub."""
import fnmatch
import os
import types

import pytest

from deltapack import hub

errors = pytest.importorskip("huggingface_hub.errors")


def _error(kind, text=""):
    """An error as the client raises it, without the HTTP response it needs to be made."""
    e = kind.__new__(kind)
    e.args = (text,)
    return e


@pytest.fixture
def site(tmp_path, monkeypatch):
    s = types.SimpleNamespace(repos={}, gated=set(), downloads=[])

    def files(repo):
        if repo in s.gated:
            raise _error(errors.GatedRepoError)
        if repo not in s.repos:
            raise _error(errors.RepositoryNotFoundError)
        return s.repos[repo]

    def save(repo, name):
        p = tmp_path / "cache" / repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        s.downloads.append(f"{repo}/{name}")
        return str(p)

    def snapshot_download(repo, revision=None, allow_patterns=()):
        for f in files(repo):
            if any(fnmatch.fnmatch(f, p) for p in allow_patterns):
                save(repo, f)
        return str(tmp_path / "cache" / repo)

    def hf_hub_download(repo, name):
        if name not in files(repo):
            raise _error(errors.EntryNotFoundError)
        return save(repo, name)

    monkeypatch.setattr(hub, "_hub", lambda: types.SimpleNamespace(
        errors=errors, snapshot_download=snapshot_download, hf_hub_download=hf_hub_download,
        list_repo_files=lambda repo, revision=None: files(repo)))
    monkeypatch.chdir(tmp_path)
    return s


@pytest.mark.parametrize("get", [lambda: hub.model("meta/Big"), lambda: hub.gguf("meta/Big/a.gguf")])
def test_a_gated_model_says_what_to_do(site, get):
    site.gated.add("meta/Big")
    with pytest.raises(ValueError) as e:
        get()
    assert "https://huggingface.co/meta/Big" in str(e.value)
    assert "accept" in str(e.value) and "HF_TOKEN" in str(e.value)
    assert "not found" not in str(e.value)


@pytest.mark.parametrize("get", [lambda: hub.model("me/None"), lambda: hub.gguf("me/None/a.gguf")])
def test_a_missing_or_private_model(site, get):
    with pytest.raises(ValueError, match="me/None: not found on Hugging Face.*HF_TOKEN"):
        get()


def test_a_repo_with_only_gguf_files_names_one(site):
    site.repos["q/M-GGUF"] = ["config.json", "M.Q2_K.gguf", "M.Q8_0.gguf", "M.f16.gguf",
                              "mmproj-M.Q8_0.gguf"]
    with pytest.raises(ValueError, match="name one of them, e.g. q/M-GGUF/M.Q8_0.gguf .3 there"):
        hub.model("q/M-GGUF")


def test_gguf_file_with_all_its_parts(site):
    names = [f"big/M-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    site.repos["q/M-GGUF"] = [*names, "other.gguf"]
    path = hub.gguf("q/M-GGUF/" + names[0])
    assert path.endswith("M-00001-of-00003.gguf") and os.path.exists(path)
    assert sorted(site.downloads) == ["q/M-GGUF/" + n for n in names]


def test_a_wrong_gguf_file_name_shows_the_right_ones(site):
    site.repos["q/M-GGUF"] = ["README.md", "M.Q4_K_M.gguf", "M.Q8_0.gguf"]
    with pytest.raises(ValueError, match="no file M.q8.gguf.*M.Q8_0.gguf, M.Q4_K_M.gguf"):
        hub.gguf("q/M-GGUF/M.q8.gguf")
    with pytest.raises(ValueError, match="no such file"):
        hub.gguf("M.q8.gguf")
