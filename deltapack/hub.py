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
