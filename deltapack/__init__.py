"""deltapack: ship a base model once, then each fine-tune as a small delta pack.

    import deltapack as dp
    dp.base("Qwen/Qwen2.5-0.5B-Instruct")
    dp.make("Qwen2.5-0.5B-Instruct.mbp", "org/my-finetune")
    model, tokenizer = dp.load("Qwen2.5-0.5B-Instruct.mbp", "my-finetune.mdp")

See README.md and SPEC.md.
"""
__version__ = "0.4.0"

__all__ = ["base", "make", "get", "gguf", "info", "load", "merge", "open", "pull", "push",
           "search", "IntegrityError"]

from .api import base, get, gguf, info, load, make, merge, open, pull, push, search  # noqa: E402
from .pack import IntegrityError  # noqa: E402
