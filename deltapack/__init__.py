"""deltapack: ship a base model once, then each fine-tune as a small delta pack.

    import deltapack as dp
    dp.base("Qwen/Qwen2.5-0.5B-Instruct")
    dp.make("Qwen2.5-0.5B-Instruct.mbp", "org/my-finetune")
    model, tokenizer = dp.load("Qwen2.5-0.5B-Instruct.mbp", "my-finetune.mdp")

See README.md and SPEC.md.
"""
__version__ = "0.2.0"

__all__ = ["base", "make", "get", "info", "load", "open", "IntegrityError"]

from .api import base, get, info, load, make, open  # noqa: E402
from .pack import IntegrityError  # noqa: E402
