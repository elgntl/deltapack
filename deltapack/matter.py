"""How much each weight of a model matters for its answers (auto-v3, SPEC §12). Needs torch.

Rounding changes a layer's weights by E, and the answers by about

    KL = ½ · mean over tokens of (what E does to the scores) · F · (the same),  F = diag(p) − p·pᵀ

For a random u with E[u·uᵀ] = F this is ½ · E[(u · change of the scores)²], and a backward pass from
u gives, for every layer at once, what a change of its output does: g. With the layer's input x,
the KL of an error E in one layer is about ½ · mean (gᵀ E x)². Rounding errors have random signs, so
of the square only the sum over weights stays: Σ rows[r] · cols[c] / total · E[r, c]²."""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import numpy as np

from . import hw

TEXTS, LENGTH, BATCH = 128, 96, 16      # texts the model writes, tokens of each, at a time
SCORES = 100_000_000                    # scores of words at a time (memory)
ROOM = 0.35                             # part of the free memory for how the inputs go together


@dataclass
class Matter:
    """rows, cols: the importance of a layer (KL per squared error), summed over the other side.
    inputs: how the inputs of a layer go together, weighted by how much they matter there.
    words: the tensors with a row for each word."""
    rows: dict = field(default_factory=dict)
    cols: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    words: set = field(default_factory=set)

    def even(self, name, shape) -> tuple[np.ndarray, np.ndarray]:
        """Importance of a layer that the model didn't use: like the middle one."""
        mean = [r.sum() / (r.size * self.cols[n].size) for n, r in self.rows.items()]
        m = float(np.median(mean)) if mean else 1.0
        return np.full(shape[0], m * shape[1], np.float32), np.full(shape[1], m * shape[0], np.float32)


def open_model(folder: str, dtype):
    """A causal LM in this dtype, from safetensors files only, without the bar that Transformers
    draws into ours."""
    import transformers
    from transformers.utils import logging
    name = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    shown = logging.is_progress_bar_enabled()
    logging.disable_progress_bar()
    try:
        return transformers.AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, use_safetensors=True, **{name: dtype}).eval()
    finally:
        if shown:
            logging.enable_progress_bar()


def load(folder: str, bytes32: int):
    """(model, tokenizer or None), on the graphics card if there is one with enough memory.
    bytes32: what the weights take in fp32."""
    instead = "or use --method auto, which doesn't run the model"
    try:
        import torch
        from transformers import AutoTokenizer
    except ImportError:
        raise ValueError("auto-v3 runs the fine-tune to see what matters in it, and that needs "
                         f"PyTorch: pip install 'deltapack[torch]', {instead}") from None
    device, free = "cpu", hw.memory()[1]
    if hw.wanted_device() != "cpu" and hw.card() is not None and torch.cuda.is_available():
        name = hw.wanted_device() if hw.wanted_device() != "auto" else "cuda"
        there = torch.cuda.mem_get_info(name)[0]
        if there > 0.8 * bytes32 or name == hw.wanted_device():
            device, free = name, there
    dtype = torch.float32 if not free or free > 1.6 * bytes32 else torch.bfloat16
    if free and free < 0.6 * bytes32:
        raise ValueError(f"auto-v3 runs the fine-tune, which takes about {0.7 * bytes32 / 1e9:.0f} "
                         f"GB of memory here, and {free / 1e9:.0f} GB is free: use a computer with "
                         f"more, {instead}")
    try:
        model = open_model(folder, dtype).to(device)
    except (OSError, ValueError, KeyError, AttributeError, ImportError) as e:
        text = (str(e).splitlines() or [""])[0]
        raise ValueError("auto-v3 is for text models that Transformers can run, and this one "
                         f"doesn't load ({text}): check it, {instead}") from None
    try:
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    except Exception:                                    # no tokenizer files: not needed
        tok = None
    return model, tok


def room() -> int:
    """Bytes for how the inputs of the layers go together (keep_inputs of measure)."""
    import torch
    free = hw.memory()[1]
    if torch.cuda.is_initialized():
        free = min(free, torch.cuda.mem_get_info()[0])
    return int(ROOM * free) if free else 1 << 30


def opening(tok, config=None) -> list[int]:
    """What comes before a question in a chat: from there the model writes its own question and
    then its answer. Without a chat format, an empty page."""
    ids = []
    if getattr(tok, "chat_template", None):
        mark = "\u0001"
        try:
            text = tok.apply_chat_template([{"role": "user", "content": mark}], tokenize=False)
        except Exception:                            # a template with rules of its own
            text = ""
        if mark in text:
            ids = tok(text.split(mark)[0], add_special_tokens=False)["input_ids"]
    if not ids:
        first = [t for x in (tok, config) for k in ("bos_token_id", "eos_token_id")
                 if (t := getattr(x, k, None)) is not None]
        ids = first[:1] or [0]
        ids = ids[0][:1] if isinstance(ids[0], list) else ids
    return list(ids)


def write_texts(model, tok, count: int, length: int, seed: int = 0, moved=None):
    """Texts by the model itself, as [count, tokens], and the first token it is judged by."""
    import torch
    ids, out, size = opening(tok, model.config), [], 64
    # Its memory of the tokens so far has a new name in newer versions of Transformers.
    known = inspect.signature(model.forward).parameters
    name = "cache" if "cache" in known else "past_key_values"
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for i in range(0, count, size):
            n = min(size, count - i)
            new = torch.tensor([ids] * n, device=model.device)
            rows, past = [new.cpu()], None
            for k in range(length):
                r = model(new, use_cache=True, **{name: past})
                past = r.get(name, None)
                p = r.logits[:, -1].float().softmax(-1).cpu()
                rows.append(torch.multinomial(p, 1, generator=gen))
                new = rows[-1].to(model.device)
                if moved:
                    moved(i + n * (k + 1) / length)
            out.append(torch.cat(rows, 1))
    # After a single token, any 4-bit copy is far off: that would be most of what is measured.
    return torch.cat(out), max(len(ids) - 1, 1)


def _find(par: dict, name: str, shape):
    """The parameter that a file calls `name`. Some files leave out the "model." in front, or have
    more there: then the one of this shape whose name ends like it, if there is only one."""
    if name in par:
        return par[name] if tuple(par[name].shape) == tuple(shape) else None
    parts, best, found = name.split(".")[::-1], 0, []
    for other, p in par.items():
        if tuple(p.shape) == tuple(shape):
            theirs = other.split(".")[::-1]
            k = next((i for i, (a, b) in enumerate(zip(parts, theirs)) if a != b),
                     min(len(parts), len(theirs)))
            if any(x.isdigit() for x in parts[k:] + theirs[k:]):
                continue                             # of another layer
            if k > best:
                best, found = k, []
            if k == best:
                found.append(p)
    return found[0] if len(found) == 1 and best > 1 else None


def measure(model, texts, start: int, names: dict, keep_inputs=(), seed: int = 0,
            moved=None) -> Matter:
    """The importance of the tensors names {name: shape} of a model for the scores after each token
    of the texts from `start` on. moved(i): the first i texts are done."""
    import torch
    out, whole = Matter(), dict(model.named_parameters())
    par = {n: p for n, shape in names.items()
           if len(shape) >= 2 and (p := _find(whole, n, shape)) is not None}
    names = list(par)
    owner = {}                                       # parameter -> modules
    of = {id(par[n]): n for n in names}
    for mod in model.modules():
        w = getattr(mod, "weight", None)
        if w is not None and id(w) in of and isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
            owner.setdefault(of[id(w)], []).append(mod)
            if isinstance(mod, torch.nn.Embedding) or mod is model.get_output_embeddings():
                out.words.add(of[id(w)])
    rows, cols, inputs, hooks = {}, {}, {}, []
    add = lambda d, n, v: d.__setitem__(n, d[n] + v if n in d else v)

    def linear(n):
        def forward(mod, args, y):
            x = args[0].detach()

            def backward(g):
                xf = x.float().flatten(0, -2)
                gf = g.float().flatten(0, -2)
                g2 = gf.square()
                x2 = xf.square()
                gs = g2.sum(-1)
                xs = x2.sum(-1)
                add(rows, n, xs @ g2)
                add(cols, n, gs @ x2)
                if n in keep_inputs:
                    v = xf * gs.sqrt()[:, None]
                    add(inputs, n, v.T @ v)
            if y.requires_grad:
                y.register_hook(backward)
        return forward

    def table(n):
        def forward(mod, args, y):
            ids = args[0].detach().reshape(-1)

            def backward(g):
                g2 = g.float().square().flatten(0, -2)
                add(rows, n, torch.zeros(par[n].shape[0], device=g2.device).index_add_(
                    0, ids, g2.sum(-1)))
                add(cols, n, g2.sum(0))
            if not y.requires_grad:                  # nothing before it asks for a gradient
                y = y.detach().requires_grad_(True)
            y.register_hook(backward)
            return y
        return forward

    def other(n):
        """Neither: from the gradient of the whole batch, which is right on average."""
        def ready(p):
            g = p.grad.float().square().flatten(1)
            add(rows, n, g.sum(1))
            add(cols, n, g.sum(0))
            p.grad = None
        return ready

    asked = {n: p.requires_grad for n, p in whole.items()}
    for p in whole.values():
        p.requires_grad_(False)
    for n in names:
        for mod in owner.get(n, ()):
            make = table if isinstance(mod, torch.nn.Embedding) else linear
            hooks.append(mod.register_forward_hook(make(n)))
        if n not in owner:
            par[n].requires_grad_(True)
            hooks.append(par[n].register_post_accumulate_grad_hook(other(n)))
    # Gradients have to flow, even though no hooked weight asks for one.
    first = model.get_input_embeddings()
    hooks.append(first.register_forward_hook(
        lambda mod, args, y: y if y.requires_grad else y.detach().requires_grad_(True),
        prepend=True))
    gen, tokens = torch.Generator(device=model.device).manual_seed(seed), 0
    try:
        words = getattr(model.get_output_embeddings(), "weight", torch.empty(1 << 16, 0)).shape[0]
        batch = max(1, min(BATCH, SCORES // (texts.shape[1] * words)))
        for i in range(0, len(texts), batch):
            x = texts[i:i + batch].to(model.device)
            z = model(x, use_cache=False).logits
            u = torch.zeros_like(z)
            with torch.no_grad():
                for k in range(len(x)):              # one text at a time: large vocabularies
                    p = z[k, start:-1].float().softmax(-1)
                    xi = torch.randn(p.shape, generator=gen, device=p.device, dtype=p.dtype)
                    xi.mul_(p.sqrt())
                    p.mul_(xi.sum(-1, keepdim=True))
                    u[k, start:-1] = xi.sub_(p)
                    tokens += len(p)
            z.backward(u)
            del z, u
            if moved:
                moved(min(i + batch, len(texts)))
    finally:
        for h in hooks:
            h.remove()
        for n, p in whole.items():
            p.requires_grad_(asked[n])
            p.grad = None
    k = 1 / (2 * max(tokens, 1))
    num = lambda t: (t.double() * k).float().cpu().numpy()
    out.rows, out.cols = ({n: num(v) for n, v in d.items()} for d in (rows, cols))
    out.inputs = {n: v.float().cpu().numpy() for n, v in inputs.items()}
    return out
