"""deltapack: ship a base model once, then each fine-tune as a small delta pack.

    import deltapack as dp
    dp.base("Qwen/Qwen2.5-0.5B-Instruct")
    dp.make("Qwen2.5-0.5B-Instruct.mbp", "org/my-finetune")
    model, tokenizer = dp.load("Qwen2.5-0.5B-Instruct.mbp", "my-finetune.mdp")

See README.md and SPEC.md.
"""
__version__ = "0.11.0"

__all__ = ["collection", "open_collection", "base", "make", "from_gguf", "get", "gguf", "info", "load", "merge", "ollama", "open", "packs",
           "pull", "push", "search", "IntegrityError"]

from .api import (base, from_gguf, get, gguf, info, load, make, merge, ollama, open, packs,  # noqa: E402
                  pull, push, search)
from .pack import IntegrityError  # noqa: E402
from .make_collection import collection, open_collection  # noqa: E402
