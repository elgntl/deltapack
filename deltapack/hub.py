"""Accept Hugging Face Hub names anywhere a local path is accepted.

- A model: a local directory / .safetensors file, or a repo id such as
  "Qwen/Qwen2.5-0.5B-Instruct" (optionally "repo@revision").
- A pack: a local .mbp/.mdp file, or "org/repo/path/file.mdp" on the Hub.

Only weights (*.safetensors) and the small model files are downloaded, into the
normal Hugging Face cache. A token is used only if one is already configured
(HF_TOKEN or `huggingface-cli login`); deltapack never asks for one.
"""
from __future__ import annotations

import os
import re

from .files import SUFFIXES

REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
HUB_FILE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+/(.+\.(mbp|mdp))$")


def _hub():
    try:
        import huggingface_hub
    except ImportError:
        raise ValueError("this needs the Hugging Face Hub client: pip install huggingface_hub") \
            from None
    return huggingface_hub


def is_repo_id(s: str) -> bool:
    return not os.path.exists(s) and bool(REPO.match(s.split("@")[0]))


def model(path_or_id: str, log=None) -> str:
    """Local path, or download a Hub model and return its snapshot directory."""
    if os.path.exists(path_or_id):
        return path_or_id
    repo, _, rev = path_or_id.partition("@")
    if not REPO.match(repo):
        raise ValueError(f"{path_or_id}: no such file or folder, and not a Hugging Face "
                         "model name like 'Qwen/Qwen2.5-0.5B-Instruct'")
    hub = _hub()
    if log:
        log(f"downloading {path_or_id} from Hugging Face (cached after the first time)")
    patterns = ["*.safetensors", "*.safetensors.index.json"] + [f"*{s}" for s in SUFFIXES]
    try:
        path = hub.snapshot_download(repo, revision=rev or None, allow_patterns=patterns)
    except hub.errors.RepositoryNotFoundError:
        raise ValueError(f"{repo}: not found on Hugging Face (private models need "
                         "`huggingface-cli login` first)") from None
    if not any(f.endswith(".safetensors") for f in os.listdir(path)):
        raise ValueError(f"{path_or_id}: no .safetensors weights in this repo "
                         "(older .bin checkpoints are not supported)")
    return path


def pack(path_or_id: str, log=None) -> str:
    """Local .mbp/.mdp, or "org/repo/file.mdp" downloaded from the Hub."""
    if os.path.exists(path_or_id):
        return path_or_id
    m = HUB_FILE.match(path_or_id)
    if not m:
        raise ValueError(f"{path_or_id}: no such file (a pack on Hugging Face is written "
                         "'org/repo/file.mdp')")
    hub = _hub()
    repo = path_or_id[: -len(m.group(1)) - 1]
    if log:
        log(f"downloading {path_or_id} from Hugging Face")
    return hub.hf_hub_download(repo, m.group(1))


# ---------- push / pull ----------------------------------------------------------

TAG = "deltapack"
CARD_START, CARD_END = "<!-- deltapack:packs", "-->"
TAG_LEN = 16


def root_tag(root: str) -> str:
    return f"deltapack-root-{root[:TAG_LEN]}"


def on_tag(root: str) -> str:
    """Tag of repos holding a delta that goes on the model with this root."""
    return f"deltapack-on-{root[:TAG_LEN]}"


def _api():
    return _hub().HfApi()


def _download(repo: str, filename: str) -> str:
    return _hub().hf_hub_download(repo, filename)


def _card_packs(text: str) -> dict:
    import json
    i = text.find(CARD_START)
    if i < 0:
        return {}
    j = text.find(CARD_END, i)
    try:
        return json.loads(text[i + len(CARD_START): j])
    except ValueError:
        return {}


def _read_card(repo: str) -> str | None:
    try:
        with open(_download(repo, "README.md"), encoding="utf-8") as f:
            return f.read()
    except Exception:
        return None


def _card(repo: str, packs: dict, old: str | None) -> str:
    """A model card: YAML header with tags (merged into an existing card's), and a
    table of the repo's packs. A card the user wrote keeps its text; only the
    deltapack part (between markers) is replaced."""
    import json
    tags = {TAG}
    base_models = set()
    for p in packs.values():
        tags.add(root_tag(p["root"]))
        if p.get("needs_root"):
            tags.add(on_tag(p["needs_root"]))
        if p.get("goes_on") and REPO.match(p["goes_on"]):
            base_models.add(p["goes_on"])
        elif p.get("model") and p["kind"] == "base pack" and REPO.match(p["model"]):
            base_models.add(p["model"])
    rows = ["| file | what it is | how to use |", "|---|---|---|"]
    for name, p in sorted(packs.items()):
        if p["kind"] == "base pack":
            what = f"4-bit base pack of `{p.get('model', '?')}`"
            use = f"`deltapack chat {repo}/{name}`"
        else:
            what = f"delta: `{p.get('goes_on', '?')}` → `{p.get('model', '?')}`"
            use = f"`deltapack pull {repo}/{name}`"
        rows.append(f"| `{name}` | {what} | {use} |")
    block = (f"{CARD_START}\n{json.dumps(packs, indent=1, sort_keys=True)}\n{CARD_END}\n"
             "## deltapack packs\n\n" + "\n".join(rows) + "\n\n"
             "Made with [deltapack](https://github.com/elgntl/deltapack). `deltapack pull` "
             "downloads a delta together with the base it goes on.\n<!-- deltapack:end -->\n")
    head, body = {}, ""
    if old:
        if old.startswith("---\n"):
            k = old.find("\n---", 4)
            head = _yaml_load(old[4:k])
            body = old[k + 4:].lstrip("\n")
        else:
            body = old
        i = body.find(CARD_START)
        if i >= 0:
            j = body.find("<!-- deltapack:end -->", i)
            body = body[:i] + body[j + len("<!-- deltapack:end -->") + 1:] if j >= 0 else body[:i]
    old_tags = head.get("tags") or []
    head["tags"] = sorted(set(old_tags) | tags)
    head.setdefault("library_name", TAG)
    if base_models and "base_model" not in head:
        head["base_model"] = sorted(base_models)
    if not body.strip():
        body = f"# {repo.split('/')[-1]}\n\n"
    return "---\n" + _yaml_dump(head) + "---\n\n" + body.rstrip("\n") + "\n\n" + block


def _yaml_load(s: str) -> dict:
    try:
        import yaml
        return yaml.safe_load(s) or {}
    except Exception:
        return {}


def _yaml_dump(d: dict) -> str:
    try:
        import yaml
        return yaml.safe_dump(d, sort_keys=False)
    except ImportError:            # simple fallback: strings and lists of strings
        import json
        out = []
        for k, v in d.items():
            if isinstance(v, list):
                out.append(f"{k}:")
                out += [f"- {json.dumps(x)}" for x in v]
            else:
                out.append(f"{k}: {json.dumps(v)}")
        return "\n".join(out) + "\n"


def push(path: str, repo: str, private: bool = False, log=None) -> str:
    """Upload a pack to a Hugging Face model repo (made if needed) and update its
    card. Needs a token with write access (HF_TOKEN or `huggingface-cli login`)."""
    from . import api as A
    if not REPO.match(repo):
        raise ValueError(f"{repo}: not a Hugging Face repo name like 'you/my-deltas'")
    i = A.info(path)
    name = os.path.basename(path)
    meta = {k: i[k] for k in ("kind", "model", "goes_on", "root", "needs_root", "bytes", "method")
            if i.get(k) is not None}
    hf = _api()
    try:
        hf.create_repo(repo, private=private, exist_ok=True)
    except Exception as e:
        if "401" in str(e) or "403" in str(e) or "token" in str(e).lower():
            raise ValueError("Hugging Face refused: log in with a write token first "
                             "(`huggingface-cli login`, or set HF_TOKEN)") from None
        raise
    if log:
        log(f"uploading {name} to {repo}")
    hf.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo,
                   commit_message=f"Add {name}")
    old = _read_card(repo)
    packs = _card_packs(old or "")
    packs[name] = meta
    hf.upload_file(path_or_fileobj=_card(repo, packs, old).encode("utf-8"),
                   path_in_repo="README.md", repo_id=repo,
                   commit_message=f"deltapack: list {name}")
    return f"{repo}/{name}"


def _find_root(root: str, near: str | None, log=None) -> str:
    """A Hub pack 'org/repo/file' whose output root is `root`: in `near` first,
    then in any repo tagged with that root."""
    repos = [near] if near else []
    try:
        repos += [m.id for m in _api().list_models(filter=root_tag(root), limit=50)
                  if m.id != near]
    except Exception:
        pass
    for r in repos:
        for name, p in _card_packs(_read_card(r) or "").items():
            if p.get("root") == root:
                return f"{r}/{name}"
    raise ValueError(f"no pack on Hugging Face makes root {root[:16]}… (looked in "
                     f"{', '.join(repos) or 'repos tagged ' + root_tag(root)}); "
                     "download the base yourself and give it first")


def _list(filter: str, limit: int, sort: str | None = None) -> list[str]:
    kw = {"sort": sort} if sort else {}
    try:
        return [m.id for m in _api().list_models(filter=filter, limit=limit, **kw)]
    except TypeError:                      # an API without sort
        return [m.id for m in _api().list_models(filter=filter, limit=limit)]


def root_of(ref: str) -> str:
    """The root a pack makes: a 64-hex root as is; a Hub pack from its repo's card
    (nothing big is downloaded); a local pack from its header."""
    if re.fullmatch(r"[0-9a-f]{64}", ref):
        return ref
    m = HUB_FILE.match(ref)
    if m and not os.path.exists(ref):
        repo = ref[: -len(m.group(1)) - 1]
        p = _card_packs(_read_card(repo) or "").get(m.group(1))
        if p and p.get("root"):
            return p["root"]
        ref = pack(ref)
    from . import api as A
    return A.info(ref)["root"]


def search(ref: str | None = None, limit: int = 50, depth: int = 3) -> list[dict]:
    """Packs on Hugging Face. With `ref` (a pack, Hub pack or root): the deltas that
    go on it, and (up to `depth` levels) the deltas that go on those, each with a
    `level`. Without: every repo's packs, most recently changed repos first."""
    out = []
    if ref is None:
        for repo in _list(TAG, limit, "last_modified"):
            for name, p in sorted(_card_packs(_read_card(repo) or "").items()):
                out.append(dict(p, ref=f"{repo}/{name}", level=0))
        return out
    seen = set()

    def walk(root, level):
        if level >= depth or root in seen:
            return
        seen.add(root)
        for repo in _list(on_tag(root), limit):
            for name, p in sorted(_card_packs(_read_card(repo) or "").items()):
                if p.get("needs_root") == root:          # the tag is a prefix: check it all
                    out.append(dict(p, ref=f"{repo}/{name}", level=level))
                    if p.get("root"):
                        walk(p["root"], level + 1)
    walk(root_of(ref), 0)
    return out


def pull(ref: str, log=None) -> list[str]:
    """Download a Hub pack and everything under it (its base and any deltas it goes
    on). Returns local paths, base first, ready for get / chat / open."""
    from . import pack as P
    from . import st
    m = HUB_FILE.match(ref)
    if not m:
        raise ValueError(f"{ref}: give a pack on Hugging Face as 'org/repo/file.mdp'")
    chain = []
    cur = ref
    for _ in range(P.MAX_LAYERS + 64):
        local = pack(cur, log)
        chain.append(local)
        meta = st.SafeFile(local).metadata
        if meta.get("format") == P.MDP:
            repo = cur[: -len(HUB_FILE.match(cur).group(1)) - 1]
            cur = _find_root(meta["base_root_sha256"], repo, log)
            continue
        return chain[::-1]
    raise ValueError(f"{ref}: chain too long")
