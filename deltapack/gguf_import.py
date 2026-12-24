"""Read GGUF models (llama.cpp, Ollama, LM Studio): as a fine-tune to make a delta
from, or to write as a normal safetensors folder.

A GGUF file usually holds rounded weights, so taken as they are they differ from the
base almost everywhere, and a delta would mostly store that rounding. But the file also
holds the grid each block was rounded on. With the base's original weights at hand:

- a weight of the base that rounds to the code in the file did not change (as far as
  the file can tell), so the base's own value is used. Unchanged tensors come out
  exactly as they are in the base, whichever quantizer or importance matrix was used;
- the others moved by the difference on that grid;
- a change that is low-rank (a merged LoRA, an abliteration) stands out from the
  rounding, which has no such structure, and is taken without it.

Without them, the file's values are used as they are.

Names and row order follow llama.cpp's converter, the other way around than
gguf_export.py, for the same model families. Tensors are computed one at a time.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from . import files as F
from . import methods as M
from . import st
from .gguf_export import (NORM_PLUS_ONE, PERMUTE_QK, SUPPORTED, _gguf, _qk_perm, llama_cpp_dir)
from .hfout import f32_to_bf16

SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
CHUNK = 1 << 22              # weights rounded at a time
KEEP = 1 << 26               # keep the grid of tensors up to this many weights in memory
ROUNDS = 6

# kind: (weights per block, bytes per block, where the codes are, the byte for all-lowest
# and for all-highest codes, how many codes, whether the scale was read back from the
# 16 bits it is stored in before the codes were chosen)
KINDS = {
    "Q8_0": (32, 34, (2, 34), 0x80, 0x7F, 256, False),
    "Q4_0": (32, 18, (2, 18), 0, 255, 16, False),
    "Q4_1": (32, 20, (4, 20), 0, 255, 16, False),
    "Q5_0": (32, 22, (2, 22), 0, 255, 32, False),
    "Q5_1": (32, 24, (4, 24), 0, 255, 32, False),
    "Q2_K": (256, 84, (16, 80), 0, 255, 4, True),
    "Q3_K": (256, 110, (0, 96), 0, 255, 8, True),
    "Q4_K": (256, 144, (16, 144), 0, 255, 16, True),
    "Q5_K": (256, 176, (16, 176), 0, 255, 32, True),
    "Q6_K": (256, 210, (0, 192), 0, 255, 64, True),
    "IQ4_NL": (32, 18, (2, 18), 0x88, None, 16, False),
    "IQ4_XS": (256, 136, (8, 136), 0x88, None, 16, False),
}
# the values of the IQ4 codes, in steps (code 8, byte 0x88, is one step)
IQ4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
               np.float32)
IQ4_MID = (IQ4[1:] + IQ4[:-1]) / 2
PLAIN = ("F32", "F16", "BF16")
IGNORE = ("rope_freqs.weight", "rope_factors_long.weight", "rope_factors_short.weight")
EXPLAINED = 0.85             # a low-rank change must account for this much of what moved


def is_gguf(ref: str) -> bool:
    return ref.lower().endswith(".gguf")


def model_name(ref: str) -> str:
    """'org/repo/Model.Q8_0-00001-of-00002.gguf' -> 'Model.Q8_0'"""
    name = os.path.basename(ref)
    return SPLIT.sub("", name) if SPLIT.search(name) else name[: -len(".gguf")]


def parts(ref: str) -> list[str]:
    """All the files of a split GGUF, given any of them."""
    m = SPLIT.search(ref)
    if not m:
        return [ref]
    stem, ext, k = ref[: m.start()], ref[-len(".gguf"):], int(m.group(2))
    return [f"{stem}-{i + 1:05d}-of-{k:05d}{ext}" for i in range(k)]


# ---------------------------------------------------------------- one tensor

class Grid:
    """A rounded matrix of a GGUF file, and the grid it was rounded on."""

    def __init__(self, gguf, raw, qtype, shape):
        self.gguf, self.raw, self.qtype, self.shape = gguf, raw, qtype, tuple(shape)
        self.known = qtype.name in KINDS
        self.cache = {}

    def _deq(self, raw):
        return self.gguf.quants.dequantize(raw, self.qtype).astype(np.float32, copy=False)

    def values(self) -> np.ndarray:
        return self._deq(self.raw).reshape(self.shape)

    def moved(self, x: np.ndarray) -> np.ndarray:
        """The file's values minus x rounded on the same grid: 0 where x rounds to the
        code in the file."""
        out = np.empty(self.shape, np.float32)
        rows = max(1, CHUNK // self.shape[1])
        for a in range(0, self.shape[0], rows):
            levels = self.cache.get(a) or self._levels(a, a + rows)
            if out.size <= KEEP:
                self.cache[a] = levels
            out[a:a + rows] = self._moved(levels, x[a:a + rows])
        return out

    def _levels(self, start, stop):
        """(values, value of the lowest code, step, code) of some rows."""
        _, size, (a, b), low, high, n, _ = KINDS[self.qtype.name]
        raw = self.raw[start:stop]
        shape = (raw.shape[0], self.shape[1])
        v = self._deq(raw).reshape(shape)
        block = np.array(raw).reshape(-1, size)
        block[:, a:b] = low
        zero = self._deq(block.reshape(raw.shape)).reshape(shape)
        if high is None:
            step, zero = zero, np.float32(0)
        else:
            block[:, a:b] = high
            step = (self._deq(block.reshape(raw.shape)).reshape(shape) - zero) / (n - 1)
        code = (v - zero) / np.where(step == 0, 1, step)
        code = np.searchsorted(IQ4_MID, code) if high is None else np.rint(code)
        return v, zero, step, code.astype(np.int16)

    def _moved(self, levels, w):
        per, _, _, _, high, n, exact = KINDS[self.qtype.name]
        v, zero, step, c = levels
        flat = step == 0
        s = np.where(flat, 1, step)
        x = (w - zero) / s
        # what the 16-bit scale may be off by, in steps
        slack = np.float32(1e-3)
        if not exact:
            slack = slack + np.float32(2.0 ** -11) * (
                np.maximum(np.abs(v), np.abs(w)) + 2 * np.abs(zero)) / np.abs(s)
        if high is None:
            edge = np.concatenate([[-np.inf], IQ4_MID, [np.inf]]).astype(np.float32)
            same = (x >= edge[c] - slack) & (x <= edge[c + 1] + slack)
            d = IQ4[c] - IQ4[np.searchsorted(IQ4_MID, x)]
        else:
            same = ((np.abs(x - c) <= 0.5 + slack) | ((c == 0) & (x < 0))
                    | ((c == n - 1) & (x > n - 1)))
            d = c - np.clip(np.rint(x), 0, n - 1)
        out = np.where(same, 0, d * s)
        if flat.any():
            # a block without a scale: its weights were too small for the grid around it
            around = np.abs(step).reshape(-1, per).max(axis=1)
            near = np.abs(w - v) <= np.repeat(around, per).reshape(w.shape)
            out = np.where(flat, np.where(near, 0, v - w), out)
        return out.astype(np.float32)


def _size(x: np.ndarray) -> float:
    return float(np.abs(x).sum(dtype=np.float64))


def low_rank_change(g: Grid, w: np.ndarray, d: np.ndarray, opt: M.Options):
    """The low-rank part of the change that stands out from the rounding, and how much of
    what moved it leaves unexplained (1: all of it). d: g.moved(w).

    Rounding noise has no structure, so its largest singular value is that of the same
    noise with random signs. What stands out of it is the change's; with that taken into
    account less has moved, so there is less noise, and more stands out: a few rounds."""
    rng = np.random.default_rng(opt.seed)
    most = min(opt.max_rank, min(w.shape) // 4)
    off = g.values() - w
    noise = off - d                                  # the base's own rounding on this grid
    first = np.vdot(noise, noise) < np.vdot(d, d)    # a large change: it shows better there
    total, best, left, r = _size(d), None, 1.0, d
    for i in range(ROUNDS):
        if first and i == 0:
            y, z = off, noise
        else:
            y = r if best is None else best + r
            z = r * rng.choice(np.array([-1, 1], np.float32), r.shape)
        top = M.top_singular(z, 1, opt.seed)[1][0]
        u, s, vt = M.top_singular(y, most + 1, opt.seed)
        k = int((s > 1.1 * top).sum())
        if not 1 <= k <= most:
            break
        new = (u[:, :k] * s[:k]) @ vt[:k]
        r_new = g.moved(w + new)
        now = _size(r_new) / total
        if now >= left:
            break
        done = now > 0.8 * left or now < 0.02
        best, r, left = new, r_new, now
        if done:
            break
    return best, r, left


def estimate(g: Grid, w: np.ndarray, opt: M.Options | None = None, whole: bool = False):
    """The fine-tune's weights, from their rounded copy and the base's weights w.

    For a delta, weights that can't be told from the base's keep its values, which costs
    nothing to store. whole: for a model on its own, take the file's values where the
    change is larger than the rounding, as they have less noise there."""
    if not g.known:
        return g.values()
    opt = opt or M.Options()
    d = g.moved(w)
    if not d.any():
        return w
    low, rest, left = low_rank_change(g, w, d, opt)
    if low is None:
        return g.values() if whole and _noisier(d, g.values() - w - d) else w + d
    # a fine-tune saved in 16 bits was rounded once more, which leaves a little too
    left = min(left, _size(g.moved(_bf16(w + low))) / _size(d))
    if left <= 1 - EXPLAINED:
        return w + low
    if whole and _noisier(rest, g.values() - w - d):
        return g.values()
    return w + low + rest


def _noisier(moved: np.ndarray, rounding: np.ndarray) -> bool:
    return np.vdot(moved, moved) > np.vdot(rounding, rounding)


def _bf16(x: np.ndarray) -> np.ndarray:
    return (f32_to_bf16(x).astype(np.uint32) << 16).view(np.float32).reshape(x.shape)


# ---------------------------------------------------------------- the file

class Reader:
    """The settings and tensors of a GGUF file (all of its parts)."""

    def __init__(self, path: str, log=None):
        self.path, self.name = path, os.path.basename(path)
        for p in parts(path):
            if not os.path.exists(p):
                raise ValueError(f"{p}: no such file" if p == path else
                                 f"{self.name} is split into {len(parts(path))} parts, and "
                                 f"{os.path.basename(p)} is not next to it")
            with open(p, "rb") as f:
                if f.read(4) != b"GGUF":
                    raise ValueError(f"{p}: not a GGUF file")
        try:
            self.gguf = _gguf(llama_cpp_dir(None, log))
        except ImportError as e:
            raise ValueError(f'reading GGUF files needs {e.name}: pip install "deltapack[gguf]"') \
                from None
        self.tensors, self.kv = {}, {}
        for p in parts(path):
            try:
                r = self.gguf.GGUFReader(p)
                kv = r.fields
                self.tensors.update((t.name, t) for t in r.tensors)
            except (ValueError, IndexError, KeyError, OverflowError, MemoryError) as e:
                raise ValueError(f"{p}: damaged or incomplete GGUF file ({e})") from None
            self.kv = {**kv, **self.kv}
        self.arch = self.get("general.architecture")
        if self.arch not in SUPPORTED:
            raise ValueError(f"{self.name} is a {self.arch} model; deltapack reads GGUF files of "
                             f"{', '.join(sorted(SUPPORTED))} models so far")

    def get(self, key: str, default=None):
        f = self.kv.get(key.replace("{arch}", getattr(self, "arch", "")))
        return default if f is None else f.contents()

    def shape(self, name: str) -> tuple:
        return tuple(int(x) for x in reversed(self.tensors[name].shape))

    def grid(self, name: str) -> Grid:
        t = self.tensors[name]
        shape = self.shape(name)
        return Grid(self.gguf, t.data, t.tensor_type, shape if len(shape) > 1 else (1, *shape))


class GgufModel:
    """A GGUF file as a model: tensors under their Hugging Face names, and model files.

    shapes: the base's tensors, name -> shape. files: the base's model files.
    source(name): the base's tensor as a TensorRef, or None if it isn't at hand.
    Works where st.open_model() and files.collect() take a path, and as a view for
    hfout.export_folder()."""

    def __init__(self, reader: Reader, shapes: dict, files: dict, source=None,
                 opt: M.Options | None = None, whole: bool = False):
        self.r, self.opt, self.whole = reader, opt, whole
        self.source = source or (lambda n: None)
        self.kept = {}                               # the last tensors computed
        self.meta = {"weights_name": "model"}
        self.names_, self.shapes = self._match(shapes)
        rows = next((s[0] for n, s in self.shapes.items() if n.endswith("embed_tokens.weight")),
                    None)
        self.files = model_files(reader, files, rows, self.untied)
        self.entries = {}
        for n, shape in self.shapes.items():
            dt = self._dtype(n)
            self.entries[n] = (dt, shape, 0, int(np.prod(shape, dtype=np.int64)) * st_bytes(dt))
        self.tensors = {n: {"kind": "raw", "dtype": e[0], "shape": list(e[1])}
                        for n, e in self.entries.items()}

    # -- which tensor is which

    def _match(self, shapes):
        r = self.r
        blocks = r.get("{arch}.block_count")
        arch = next(k for k, v in r.gguf.MODEL_ARCH_NAMES.items() if v == r.arch)
        table = r.gguf.get_tensor_name_map(arch, blocks)
        names, out, bad = {}, {}, []
        for n, shape in shapes.items():
            shape = tuple(shape)
            g = table.get_name(n, try_suffixes=(".weight", ".bias"))
            if g is None and n.endswith("rotary_emb.inv_freq"):
                names[n], out[n] = None, shape       # a fixed table some old models carry
                continue
            if g == "output.weight" and g not in r.tensors:
                g = "token_embd.weight"              # tied in the file
            if g not in r.tensors:
                bad.append(f"it has no {n}")
                continue
            have = r.shape(g)
            vocab = g in ("token_embd.weight", "output.weight", "output.bias")
            if have[1:] != shape[1:] or (have[0] != shape[0] and not vocab):
                bad.append(f"{n} is {list(have)} there and {list(shape)} in the base")
            elif have[0] < shape[0] and r.arch == "gemma3" and self.source(n) is not None:
                have = shape                         # llama.cpp drops Gemma 3's padding rows
            names[n], out[n] = g, have
        extra = sorted(set(r.tensors) - set(names.values()) - set(IGNORE))
        self.untied = False
        if extra == ["output.weight"] and "token_embd.weight" in names.values():
            extra = []
            emb = next(n for n, g in names.items() if g == "token_embd.weight")
            if not self._same_table("output.weight", "token_embd.weight"):
                self.untied = True
                head = re.sub(r"(model\.)?embed_tokens\.weight$", "lm_head.weight", emb)
                names[head], out[head] = "output.weight", r.shape("output.weight")
        bad += [f"the base has no {g}" for g in extra]
        if bad:
            more = f" (and {len(bad) - 1} more differences)" if len(bad) > 1 else ""
            raise ValueError(f"{r.name} doesn't fit this base model: {bad[0]}{more}")
        return names, dict(sorted(out.items()))

    def _same_table(self, one: str, two: str) -> bool:
        """Are two tables one, up to their rounding? (A sample of rows.)"""
        a, b = self.r.grid(one), self.r.grid(two)
        if a.shape != b.shape:
            return False
        rows = np.linspace(0, a.shape[0] - 1, min(a.shape[0], 2048)).astype(int)
        x, y = (g._deq(np.ascontiguousarray(g.raw.reshape(g.shape[0], -1)[rows])
                       if g.qtype.name not in PLAIN else g.raw.reshape(g.shape[0], -1)[rows])
                .reshape(len(rows), -1) for g in (a, b))
        # rounding to 4 bits is off by about 0.1 of the weights' size, 2 bits by 0.3
        return float(np.linalg.norm(x - y)) <= 0.5 * float(np.linalg.norm(y))

    def _dtype(self, n: str) -> str:
        t = self.source(n)
        if t is not None:
            return t.dtype
        kind = self.r.tensors[self.names_[n]].tensor_type.name
        return kind if kind in PLAIN else "F16"

    # -- one tensor

    def _weights(self, n: str) -> np.ndarray:
        """fp32 values, in Hugging Face's row order."""
        g, shape, r = self.names_[n], self.shapes[n], self.r
        t = self.source(n)
        w = st.to_f32(t) if t is not None and t.dtype in st.FLOAT_DTYPES else None
        if g is None:
            if w is None:
                raise ValueError(f"{r.name} has no {n}, and the base's isn't at hand")
            return w
        grid = r.grid(g)
        one = 1 if r.arch in NORM_PLUS_ONE and n.endswith("norm.weight") else 0
        perm = None
        if r.arch in PERMUTE_QK:
            heads = r.get("{arch}.attention.head_count")
            if re.search(r"self_attn\.q_proj\.(weight|bias)$", n):
                perm = _qk_perm(shape[0], heads)
            elif re.search(r"self_attn\.k_proj\.(weight|bias)$", n):
                perm = _qk_perm(shape[0], r.get("{arch}.attention.head_count_kv", heads))
        rows = slice(None) if perm is None else np.argsort(perm)
        if w is None:
            v = grid.values().reshape(r.shape(g))
            return (v - np.float32(one))[rows]
        have = r.shape(g)
        common = min(have[0], w.shape[0])
        x = w[:common] if perm is None else w[perm]
        kind = grid.qtype.name
        if kind in PLAIN or len(have) == 1:
            v = grid.values().reshape(have)
            y = v[:common]
            same = {"F16": lambda z: z.astype(np.float16).astype(np.float32),
                    "BF16": _bf16}.get(kind, lambda z: z)((x + np.float32(one)).astype(np.float32)) == y
            got = np.where(same, x, y - np.float32(one))
        else:
            v = None
            part = grid if common == have[0] else Grid(r.gguf, grid.raw[:common], grid.qtype,
                                                       (common, *have[1:]))
            got = estimate(part, x, self.opt, self.whole)
        got = got[rows]
        if shape[0] > common:                        # new rows, or padding rows left out
            if have[0] > common:
                rest = (v if v is not None else grid.values())[common:]
            else:
                rest = w[common:]
            got = np.concatenate([got, rest])
        return got

    def get(self, n: str) -> st.TensorRef:
        if n not in self.kept:
            dt, shape = self.entries[n][:2]
            t = self.source(n)
            if self.names_[n] is None or (t is not None and t.dtype not in st.FLOAT_DTYPES):
                self.kept[n] = t
                return t
            x = self._weights(n)
            if t is not None and tuple(t.shape) == x.shape and np.array_equal(x, st.to_f32(t)):
                a = t.array                          # not even rounded again
            elif dt == "BF16":
                a = f32_to_bf16(x).reshape(shape)
            else:
                a = np.ascontiguousarray(x, {"F16": "<f2", "F32": "<f4", "F64": "<f8"}[dt])
            while len(self.kept) >= 2:
                self.kept.pop(next(iter(self.kept)))
            self.kept[n] = st.TensorRef(n, dt, tuple(shape), a)
        return self.kept[n]

    def get_bytes(self, n: str) -> bytes:
        return np.ascontiguousarray(self.get(n).array).tobytes()

    raw = get_bytes

    # -- as a model, and as a view

    def open_model(self) -> dict:
        return dict.fromkeys(self.entries, self)

    def names(self):
        return list(self.entries)

    def file_bytes(self, name: str) -> bytes:
        return self.files[name]


def st_bytes(dtype: str) -> int:
    return {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}.get(dtype, 8)


# ---------------------------------------------------------------- the model files

def _load(files: dict, name: str) -> dict:
    try:
        d = json.loads(files.get(name, b"{}"))
    except ValueError:
        d = {}
    return d if isinstance(d, dict) else {}


def _dump(d: dict) -> bytes:
    return (json.dumps(d, indent=2, ensure_ascii=False) + "\n").encode()


def _text(token) -> str | None:
    return token.get("content") if isinstance(token, dict) else token


def model_files(r: Reader, files: dict, rows: int | None, untied: bool) -> dict:
    """The base's model files, with what the GGUF file says differently: its chat
    template, end token, added tokens, vocabulary size and output layer."""
    out = dict(files)
    cfg = _load(files, "config.json")
    change = {}
    if untied:
        change["tie_word_embeddings"] = False
    if rows and cfg.get("vocab_size") not in (None, rows):
        change["vocab_size"] = rows
    if change:
        out["config.json"] = _dump({**cfg, **change})

    tok_cfg = _load(files, "tokenizer_config.json")
    changed = False
    template = r.get("tokenizer.chat_template")
    if template:
        now = files.get("chat_template.jinja")
        own = tok_cfg.get("chat_template")
        if now is not None:
            if now.decode("utf-8", "replace").strip() != template.strip():
                out["chat_template.jinja"] = template.encode()
        elif isinstance(own, list):                  # several named templates
            for t in own:
                if t.get("name") == "default" and t.get("template", "").strip() != template.strip():
                    t["template"], changed = template, True
        elif own is not None or "tokenizer_config.json" in files:
            if (own or "").strip() != template.strip():
                tok_cfg["chat_template"], changed = template, True
        else:
            out["chat_template.jinja"] = template.encode()

    tokens = r.get("tokenizer.ggml.tokens") or []
    changed |= _added_tokens(r, tokens, files, tok_cfg, out)
    end = r.get("tokenizer.ggml.eos_token_id")
    if end is not None and end < len(tokens):
        gen = _load(files, "generation_config.json")
        ids = gen.get("eos_token_id", cfg.get("eos_token_id"))
        ids = ids if isinstance(ids, list) else [] if ids is None else [ids]
        if end not in ids:
            out["generation_config.json"] = _dump({**gen, "eos_token_id": [end, *ids]})
        text = tokens[end]
        for name, d in (("tokenizer_config.json", tok_cfg),
                        ("special_tokens_map.json", _load(files, "special_tokens_map.json"))):
            old = d.get("eos_token")
            if old is None or _text(old) == text or end in ids:
                continue
            d["eos_token"] = {**old, "content": text} if isinstance(old, dict) else text
            if name == "tokenizer_config.json":
                changed = True
            else:
                out[name] = _dump(d)
    if changed:
        out["tokenizer_config.json"] = _dump(tok_cfg)
    return out


def _added_tokens(r: Reader, tokens: list, files: dict, tok_cfg: dict, out: dict) -> bool:
    """Tokens the fine-tune added or renamed, written into tokenizer.json. Returns whether
    tok_cfg changed too."""
    tj = _load(files, "tokenizer.json")
    vocab = (tj.get("model") or {}).get("vocab")
    if not tokens or not vocab:
        return False
    words = ({i: t for t, i in vocab.items()} if isinstance(vocab, dict)
             else {i: t[0] for i, t in enumerate(vocab)})
    added = {t["id"]: t for t in tj.get("added_tokens", [])}
    plain = lambda t: t.replace("\u2581", " ")
    new, other = {}, 0
    for i, t in enumerate(tokens):
        old = added[i]["content"] if i in added else words.get(i)
        if old == t or (old is not None and plain(old) == plain(t)):
            continue
        if re.fullmatch(r"\[PAD\d+\]|<pad\d+>", t):   # llama.cpp's filler for unused rows
            continue
        if old is None or i in added:
            new[i] = t
        else:
            other += 1
    if other > len(tokens) // 20:
        raise ValueError(f"{r.name} doesn't fit this base model: {other:,} of its "
                         f"{len(tokens):,} words are different ones")
    if not new:
        return False
    kinds = r.get("tokenizer.ggml.token_type") or []
    decoder = tok_cfg.get("added_tokens_decoder")
    for i, t in new.items():
        e = {"content": t, "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False, "special": i < len(kinds) and kinds[i] == 3}
        added[i] = {"id": i, **e}
        if isinstance(decoder, dict):
            decoder[str(i)] = e
    tj["added_tokens"] = [added[i] for i in sorted(added)]
    out["tokenizer.json"] = _dump(tj)
    return isinstance(decoder, dict)


# ---------------------------------------------------------------- opening one

def on_pack(path: str, parent, weights: str | None, opt=None, log=None) -> GgufModel:
    """The GGUF file as a fine-tune of the model in `parent` (a pack view); weights: that
    model's original weights, if at hand."""
    r = Reader(path, log)
    own = st.open_model(weights) if weights else {}

    def source(n):
        if n in own:
            return own[n].get(n)
        e = parent.tensors.get(n)
        if e is not None and e["kind"] == "raw":     # stored as it was
            return st.from_bytes(n, e["dtype"], tuple(e["shape"]), parent.raw(n))
        return None

    return GgufModel(r, {n: e["shape"] for n, e in parent.tensors.items()},
                     {n: parent.file_bytes(n) for n in parent.files}, source, opt)


def on_model(path: str, base: str, log=None) -> GgufModel:
    """The GGUF file as a fine-tune of the model in folder `base`."""
    own = st.open_model(base)
    return GgufModel(Reader(path, log), {n: f.entries[n][1] for n, f in own.items()},
                     F.collect(base), lambda n: own[n].get(n) if n in own else None, whole=True)


def alone(path: str, log=None) -> GgufModel:
    """The GGUF file by itself: transformers reads its settings and tokenizer."""
    import tempfile
    r = Reader(path, log)
    try:
        import torch
        import transformers
    except ImportError:
        raise ValueError("without --base this needs PyTorch and transformers: "
                         'pip install "deltapack[gguf]"') from None
    d, f = os.path.split(os.path.abspath(path))
    try:
        cfg = transformers.AutoConfig.from_pretrained(d, gguf_file=f)
        tok = transformers.AutoTokenizer.from_pretrained(d, gguf_file=f)
        if (getattr(cfg, "pad_token_id", None) or 0) >= cfg.vocab_size:
            cfg.pad_token_id = None                  # a default for another vocabulary
        if hasattr(cfg, "query_pre_attn_scalar"):    # Gemma: not in the file; as llama.cpp does
            big = r.get("{arch}.block_count") == {"gemma2": 46, "gemma3": 62}.get(r.arch)
            cfg.query_pre_attn_scalar = (
                r.get("{arch}.embedding_length") // r.get("{arch}.attention.head_count") if big
                else r.get("{arch}.attention.key_length", cfg.query_pre_attn_scalar))
        with torch.device("meta"):
            m = transformers.AutoModelForCausalLM.from_config(cfg)
    except Exception as e:
        raise ValueError(f"transformers can't read the settings of {r.name} ({e}); give the model "
                         "it was fine-tuned from with --base") from None
    tied = "output.weight" not in r.tensors
    m.config.tie_word_embeddings = tied
    m.config.architectures = [type(m).__name__]
    shapes = {n: tuple(t.shape) for n, t in m.state_dict().items()
              if not (tied and n.endswith("lm_head.weight"))}
    kinds = [t.tensor_type.name for t in r.tensors.values() if len(t.shape) > 1]
    main = max(set(kinds), key=kinds.count)
    m.config.dtype = {"BF16": torch.bfloat16, "F32": torch.float32}.get(main, torch.float16)
    with tempfile.TemporaryDirectory(prefix="deltapack-") as tmp:
        m.config.save_pretrained(tmp)
        tok.save_pretrained(tmp)
        files = F.collect(tmp)
    return GgufModel(r, shapes, files)


def notes(r: Reader) -> list[str]:
    """What to know about a file read without its base."""
    out = []
    from_ = re.match(r"https://huggingface\.co/([\w.-]+/[\w.-]+)$",
                     r.get("general.base_model.0.repo_url") or "")
    if any(t.tensor_type.name not in PLAIN for t in r.tensors.values()):
        out.append("note: the weights are as rounded as in the file. If it is a fine-tune, add "
                   f"--base {from_.group(1) if from_ else 'MODEL'} (the model it was made from) "
                   "to undo most of that")
    if r.arch in ("llama", "qwen2", "qwen3") and not r.get("{arch}.rope.freq_base"):
        out.append("note: this file leaves out the model's rope_theta, so config.json has 10000, "
                   "as llama.cpp assumes; check it against the original model, or use --base")
    if "rope_freqs.weight" in r.tensors:
        out.append("note: this model scales its positions (as Llama 3.1 does), and GGUF files "
                   "don't say how; check rope_scaling in config.json, or use --base")
    return out
