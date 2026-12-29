"""`deltapack chat`: talk to base + deltas in the terminal (needs torch + transformers)."""
from __future__ import annotations

import sys

from .api import load, no_length_limit


def run(base: str, deltas, prompt: str | None = None, system: str | None = None,
        max_new_tokens: int = 256, temperature: float = 0.7, device: str | None = None,
        strength: float | None = None):
    model, tok = load(base, *deltas, device=device, quiet=False, strength=strength)
    if tok is None:
        raise ValueError("this pack has no tokenizer files, so it can't chat")
    import torch                                    # seconds: load() has said so by now
    from transformers import TextStreamer
    no_length_limit(model.generation_config)
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    history = [{"role": "system", "content": system}] if system else []

    def answer(text: str) -> str:
        history.append({"role": "user", "content": text})
        if tok.chat_template:
            enc = tok.apply_chat_template(history, add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True)
        else:
            enc = tok(text, return_tensors="pt")
        enc = {k: v.to(model.device) for k, v in enc.items()}
        kw = dict(max_new_tokens=max_new_tokens, streamer=streamer,
                  pad_token_id=tok.pad_token_id or tok.eos_token_id)
        kw.update(do_sample=True, temperature=temperature) if temperature > 0 else \
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = model.generate(**enc, **kw)
        reply = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        history.append({"role": "assistant", "content": reply})
        return reply

    if prompt is not None:
        print(f"> {prompt}")
        answer(prompt)
        return
    print("chat ready: type a message, or an empty line / Ctrl-D to quit", file=sys.stderr)
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            print()
            return
        if not text:
            return
        answer(text)
