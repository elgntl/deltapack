"""Accept Hugging Face Hub names anywhere a local path is accepted.

- A model: a local directory / .safetensors file, or a repo id such as
  "Qwen/Qwen2.5-0.5B-Instruct" (optionally "repo@revision").
- A pack: a local .mbp/.mdp file, "org/repo/path/file.mdp" on the Hub, or
  "org/repo" for a repo that holds one delta (or one base pack).
- Under a delta, the packs it goes on are found by fingerprint (resolve): next
  to it, in the current folder, among downloaded packs, then on the Hub.

Only weights (*.safetensors) and the small model files are downloaded, into the
normal Hugging Face cache. A token is used only if one is already configured
(HF_TOKEN or `hf auth login`); deltapack never asks for one.
"""
from __future__ import annotations

import os
import re

from .files import SUFFIXES

REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
HUB_FILE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+/(.+\.(mbp|mdp))$")
GGUF_FILE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+/(.+\.gguf)$", re.I)
PACK_EXT = (".mbp", ".mdp")


def _hub():
    try:
        import huggingface_hub
        import huggingface_hub.errors  # not loaded by the line above
    except ImportError:
        raise ValueError("this needs the Hugging Face Hub client: pip install huggingface_hub") \
            from None
    return huggingface_hub


def _no_access(repo: str, e: Exception) -> ValueError:
    """The error for a repo that Hugging Face doesn't give out."""
    sign_in = "set HF_TOKEN or run `hf auth login`"
    if type(e).__name__ == "GatedRepoError":
        return ValueError(f"{repo} is gated: open https://huggingface.co/{repo} and accept its "
                          f"terms, then sign in with a token of the same account ({sign_in})")
    return ValueError(f"{repo}: not found on Hugging Face (for a private one, sign in first: "
                      f"{sign_in})")


def _repo_of(model: str | None) -> str | None:
    """The Hub repo of a model or GGUF file named the Hub's way; None for a local one."""
    if model and GGUF_FILE.match(model):
        return "/".join(model.split("/")[:2])
    return model if model and REPO.match(model) else None


def is_repo_id(s: str) -> bool:
    return not os.path.exists(s) and bool(REPO.match(s.split("@")[0]))


def model(path_or_id: str, log=None) -> str:
    """Local path, or download a Hub model and return its snapshot directory."""
    if path_or_id.lower().endswith(".gguf"):
        raise ValueError(f"{path_or_id} is a GGUF file, and this needs a normal model: write one "
                         f"with `deltapack from-gguf {path_or_id} -o FOLDER` and use that folder")
    if os.path.exists(path_or_id):
        return path_or_id
    repo, _, rev = path_or_id.partition("@")
    if not REPO.match(repo):
        raise ValueError(f"{path_or_id}: no such file or folder, and not a Hugging Face "
                         "model name like 'Qwen/Qwen2.5-0.5B-Instruct'")
    hub = _hub()
    if log:
        log(f"{path_or_id}: from Hugging Face (downloaded only the first time)")
    patterns = ["*.safetensors", "*.safetensors.index.json"] + [f"*{s}" for s in SUFFIXES]
    try:
        path = hub.snapshot_download(repo, revision=rev or None, allow_patterns=patterns)
    except hub.errors.RepositoryNotFoundError as e:         # also the gated ones
        raise _no_access(repo, e) from None
    if not any(f.endswith(".safetensors") for f in os.listdir(path)):
        found = _gguf_files(hub, repo, rev or None)
        if found:
            raise ValueError(f"{repo} holds GGUF files: name one of them, e.g. {repo}/{found[0]} "
                             f"({len(found)} there; the larger the file, the closer the result)")
        raise ValueError(f"{path_or_id}: no .safetensors weights in this repo "
                         "(older .bin checkpoints are not supported)")
    return path


def _gguf_files(hub, repo: str, rev=None) -> list[str]:
    """The GGUF models in a repo, the best to start from first."""
    return sorted((f for f in hub.list_repo_files(repo, revision=rev)
                   if f.lower().endswith(".gguf") and "mmproj" not in f.lower()), key=_closeness)


def _closeness(name: str) -> tuple:
    """Sort GGUF files by how close they are to the original: 8 bits first (16 bits are
    twice the download for little more), then the rest."""
    order = ("q8_0", "q6_k", "bf16", "f16", "fp16", "q5_k_m", "q5", "q4_k_m", "q4")
    return next((i for i, k in enumerate(order) if k in name.lower()), len(order)), name


def gguf(path_or_id: str, log=None) -> str:
    """Local .gguf file, or "org/repo/file.gguf" downloaded from the Hub (all its parts,
    if it is split)."""
    from .gguf_import import parts
    if os.path.exists(path_or_id):
        return path_or_id
    m = GGUF_FILE.match(path_or_id)
    if not m:
        raise ValueError(f"{path_or_id}: no such file (a GGUF file on Hugging Face is written "
                         "'org/repo/file.gguf')")
    hub = _hub()
    repo = path_or_id[: -len(m.group(1)) - 1]
    if log:
        log(f"{path_or_id}: from Hugging Face (downloaded only the first time)")
    try:
        got = {f: hub.hf_hub_download(repo, f) for f in parts(m.group(1))}
    except hub.errors.RepositoryNotFoundError as e:
        raise _no_access(repo, e) from None
    except hub.errors.EntryNotFoundError:
        there = _gguf_files(hub, repo)
        raise ValueError(f"{repo} on Hugging Face has no file {m.group(1)}" + (
            "; it has " + ", ".join(there[:8]) + (", …" if len(there) > 8 else "")
            if there else "")) from None
    return got[m.group(1)]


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


# ---------- packs by name: fetch / resolve / cached ------------------------------

def _cache_dir() -> str:
    try:
        from huggingface_hub import constants
        return constants.HF_HUB_CACHE
    except ImportError:
        return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def cached_packs() -> list[tuple[str, str]]:
    """Packs downloaded from the Hub: [('org/repo/file', local path)], one per file
    (the newest snapshot's)."""
    import glob
    out = {}
    for d in glob.glob(os.path.join(_cache_dir(), "models--*--*", "snapshots", "*")):
        repo = os.path.basename(os.path.dirname(os.path.dirname(d)))[len("models--"):]
        repo = repo.replace("--", "/", 1)
        for root, _, files in os.walk(d):
            for f in files:
                if f.endswith(PACK_EXT):
                    p = os.path.join(root, f)
                    ref = f"{repo}/{os.path.relpath(p, d).replace(os.sep, '/')}"
                    if os.path.exists(p) and (ref not in out or
                                              os.path.getmtime(p) > os.path.getmtime(out[ref])):
                        out[ref] = p
    return sorted(out.items())


def _repo_packs(repo: str) -> list[str]:
    """The pack files in a Hub repo; from the download cache when offline."""
    _hub()                                     # a clear error if the client is missing
    try:
        files = _api().list_repo_files(repo)
    except Exception as e:
        if type(e).__name__ in ("RepositoryNotFoundError", "GatedRepoError"):
            raise _no_access(repo, e) from None
        files = [r[len(repo) + 1:] for r, _ in cached_packs() if r.startswith(repo + "/")]
        if not files:
            raise ValueError(f"{repo}: can't reach Hugging Face ({type(e).__name__}) and "
                             "nothing from this repo was downloaded before") from None
    return sorted(f for f in files if f.endswith(PACK_EXT))


def fetch(ref: str, log=None) -> tuple[str, str | None]:
    """One pack, named any way -> (local path, the Hub repo it came from or None).
    'org/repo' means the repo's one delta (or, with no delta, its one base pack)."""
    if os.path.isfile(ref):
        return ref, None
    if os.path.isdir(ref):
        raise ValueError(f"{ref} is a folder: give a .mbp or .mdp file (to make a base pack "
                         f"from a model folder: deltapack base {ref})")
    m = HUB_FILE.match(ref)
    if m:
        return pack(ref, log), ref[: -len(m.group(1)) - 1]
    if ref.endswith(PACK_EXT) or not REPO.match(ref):
        raise ValueError(f"{ref}: no such file (a pack on Hugging Face is written "
                         "'org/repo' or 'org/repo/file.mdp')")
    packs = _repo_packs(ref)
    pick = [p for p in packs if p.endswith(".mdp")] or packs
    if not pick:
        raise ValueError(f"{ref} has no deltapack packs. If it is a model, make a base pack "
                         f"from it with: deltapack base {ref}")
    if len(pick) > 1:
        raise ValueError(f"{ref} holds {len(pick)} packs; name one: "
                         + ", ".join(f"{ref}/{p}" for p in pick))
    return pack(f"{ref}/{pick[0]}", log), ref


_ROOTS: dict = {}


def out_root(path: str) -> str | None:
    """The root of the model a pack makes (a base pack's own, a delta's output)."""
    from . import pack as P
    from . import st
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key not in _ROOTS:
        try:
            m = st.SafeFile(path).metadata
            _ROOTS[key] = m.get("root_sha256") if m.get("format") == P.MBP \
                else m.get("root_sha256_out")
        except Exception:
            _ROOTS[key] = None
    return _ROOTS[key]


def find_local(root: str, dirs=(), *, exclude=()) -> str | None:
    """A pack on this computer that makes `root`: in `dirs`, then among downloads."""
    seen = set()
    for d in dirs:
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for f in names:
            p = os.path.abspath(os.path.join(d, f))
            if f.endswith(PACK_EXT) and p not in seen and os.path.isfile(p):
                seen.add(p)
                if out_root(p) == root and os.path.realpath(p) not in exclude:
                    return p
    for _, p in cached_packs():
        if out_root(p) == root and os.path.realpath(p) not in exclude:
            return p
    return None


def resolve(refs, log=None, known=()) -> list[str]:
    """Packs named any way -> local paths, base first. When the first is a delta,
    the packs under it (its base, and any deltas it goes on) are added, found by
    fingerprint: among `known` files, next to it, in the current folder, among
    downloaded packs, then on the Hub."""
    from . import pack as P
    from . import st
    refs = list(refs)
    if not refs:
        raise ValueError("no pack given")
    got = [fetch(r, log) for r in refs]
    path, repo = got[0]
    below = []
    # A template-only update can share its parent's tensor root. Walk distinct
    # pack paths, allowing such a delta while never choosing it as its own parent.
    visited = {os.path.realpath(p) for p, _ in got}
    hub_seen = {r for r in refs if HUB_FILE.match(r)}
    if repo:
        hub_seen.add(f"{repo}/{os.path.basename(path)}")
    for _ in range(P.MAX_LAYERS + 64):
        meta = st.SafeFile(path).metadata
        if meta.get("format") != P.MDP:
            return below[::-1] + [p for p, _ in got]
        root = meta["base_root_sha256"]
        local = next((p for p in known if out_root(p) == root
                      and os.path.realpath(p) not in visited), None) or find_local(
            root, [os.path.dirname(os.path.abspath(path)), os.getcwd()], exclude=visited)
        if local:
            path = local
        else:
            ref = _find_root(root, repo, log, meta.get("parent_id"), exclude=hub_seen)
            hub_seen.add(ref)
            path = pack(ref, log)
            repo = ref[: -len(HUB_FILE.match(ref).group(1)) - 1]
        real = os.path.realpath(path)
        if real in visited:
            raise ValueError(f"{refs[0]}: cycle in pack chain at {path}")
        visited.add(real)
        if log:
            log(f"goes on: {path}")
        below.append(path)
    raise ValueError(f"{refs[0]}: chain too long")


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
    """A model card: YAML header with tags (merged into an existing card's), how to
    use the packs, and a table of them. A card the user wrote keeps its text; only
    the deltapack part (between markers) is replaced."""
    import json
    from .ui import size
    tags = {TAG}
    sources, licenses = set(), set()
    for p in packs.values():
        tags.add(root_tag(p["root"]))
        if p.get("needs_root"):
            tags.add(on_tag(p["needs_root"]))
        if _repo_of(p.get("model")):
            sources.add(_repo_of(p["model"]))
        if p.get("license"):
            licenses.add(p["license"])
    names = sorted(packs)
    deltas = [n for n in names if packs[n]["kind"] != "base pack"]
    one = len(names) == 1
    ref = repo if one else f"{repo}/{(deltas or names)[0]}"
    lines = []
    if one and deltas:
        p = packs[names[0]]
        lines.append(f"A [deltapack](https://github.com/elgntl/deltapack) delta: "
                     f"`{p.get('model', '?')}` as a {size(p.get('bytes', 0))} change to the 4-bit "
                     f"base pack of `{p.get('goes_on', '?')}`. deltapack downloads the base "
                     "pack once and every fine-tune of it as a small delta.")
    elif one:
        p = packs[names[0]]
        lines.append(f"The 4-bit [deltapack](https://github.com/elgntl/deltapack) base pack of "
                     f"`{p.get('model', '?')}`. Fine-tunes of it ship as small deltas that "
                     f"go on this pack: `deltapack search {repo}` lists them.")
    else:
        lines.append("Packs for [deltapack](https://github.com/elgntl/deltapack): a 4-bit base "
                     "pack is downloaded once, and each fine-tune of it as a small delta.")
    lines += ["", "```bash", 'pip install "deltapack[torch]"',
              f"deltapack chat {ref}" + ("            # downloads the base it goes on too"
                                          if deltas else ""),
              f"deltapack get {ref} -o model/    # a normal Hugging Face model folder",
              f"deltapack ollama {ref}          # into Ollama", "```", ""]
    rows = ["| file | what it is | size |", "|---|---|---|"]
    for name in names:
        p = packs[name]
        what = (f"4-bit base pack of `{p.get('model', '?')}`" if p["kind"] == "base pack"
                else f"delta: `{p.get('goes_on', '?')}` → `{p.get('model', '?')}`")
        rows.append(f"| `{name}` | {what} | {size(p['bytes']) if p.get('bytes') else '?'} |")
    lic = (f", under its license ({', '.join(sorted(licenses))})" if licenses else
           ", under its license")
    owners = ", ".join(f"`{m}`" for m in sorted(sources)) or "the original model"
    block = (f"{CARD_START}\n{json.dumps(packs, indent=1, sort_keys=True)}\n{CARD_END}\n"
             "## Use it\n\n" + "\n".join(lines) + "\n".join(rows) + "\n\n"
             f"The weights are those of {owners}{lic}. Made with "
             "[deltapack](https://github.com/elgntl/deltapack): its packs check every tensor "
             "against hashes, and a delta only goes on the exact base pack it was made for.\n"
             "<!-- deltapack:end -->\n")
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
    if sources and "base_model" not in head:
        head["base_model"] = sorted(sources)
        head["base_model_relation"] = "quantized"
    if len(licenses) == 1 and "license" not in head:
        head["license"] = next(iter(licenses))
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


def _license(model: str) -> str | None:
    """The license on a Hub model's card ('apache-2.0', ...), if it has one."""
    model = _repo_of(model)
    if not model:
        return None
    try:
        cd = getattr(_api().model_info(model), "card_data", None)
        cd = cd.to_dict() if hasattr(cd, "to_dict") else (cd or {})
        return cd.get("license_name") if cd.get("license") == "other" and \
            cd.get("license_name") else cd.get("license")
    except Exception:
        return None


def default_repo(path: str) -> str:
    """'<your user name>/<pack name>-deltapack'."""
    try:
        user = _api().whoami()["name"]
    except Exception:
        raise ValueError("give a repo name (you/name), or log in first so it can be your user "
                         "name: `hf auth login` or HF_TOKEN") from None
    return f"{user}/{os.path.splitext(os.path.basename(path))[0]}-deltapack"


def push(path: str, repo: str | None = None, private: bool = False, log=None, go=None) -> str:
    """Upload a pack to a Hugging Face model repo (made if needed; default
    '<you>/<pack name>-deltapack') and update its card. Needs a token with write
    access (HF_TOKEN or `hf auth login`). go: a ui.Steps to show the steps with."""
    from . import api as A
    step = go.step if go else lambda *a, **kw: None
    step("Looking up the repo")
    repo = repo or default_repo(path)
    if not REPO.match(repo):
        raise ValueError(f"{repo}: not a Hugging Face repo name like 'you/my-deltas'")
    i = A.info(path)
    name = os.path.basename(path)
    meta = {k: i[k] for k in ("kind", "model", "goes_on", "root", "needs_root", "bytes", "method")
            if i.get(k) is not None}
    lic = _license(i.get("model", ""))
    if lic:
        meta["license"] = lic
    hf = _api()
    try:
        hf.create_repo(repo, private=private, exist_ok=True)
    except Exception as e:
        if "401" in str(e) or "403" in str(e) or "token" in str(e).lower():
            raise ValueError("Hugging Face refused: log in with a write token first "
                             "(`hf auth login`, or set HF_TOKEN)") from None
        raise
    step(f"Uploading {name}", still=True)
    if log:
        log(f"uploading {name} to {repo}")
    hf.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo,
                   commit_message=f"Add {name}")
    step("Updating the repo's page")
    old = _read_card(repo)
    packs = _card_packs(old or "")
    packs[name] = meta
    hf.upload_file(path_or_fileobj=_card(repo, packs, old).encode("utf-8"),
                   path_in_repo="README.md", repo_id=repo,
                   commit_message=f"deltapack: list {name}")
    return f"{repo}/{name}"


def _find_root(root: str, near: str | None, log=None, label: str | None = None,
               *, exclude=()) -> str:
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
            if p.get("root") == root and f"{r}/{name}" not in exclude:
                return f"{r}/{name}"
    hint = (f" If it is the base pack of {label}, `deltapack base {label}` remakes it "
            "(with the deltapack version that made the delta)." if label and REPO.match(label)
            else "")
    raise ValueError(f"the pack this delta goes on (root {root[:16]}…) is not on this computer "
                     f"or on Hugging Face (looked in {', '.join(repos) or 'repos tagged ' + root_tag(root)}"
                     "); give it first, e.g. deltapack chat BASE.mbp DELTA.mdp." + hint)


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
    return resolve([ref], log)
