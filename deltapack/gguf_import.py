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
gguf_export.py, for the same model families. Tensors are computed one at a time, and
each a few rows at a time: only finding a low-rank change takes a copy of the matrix.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import threading
from dataclasses import dataclass

import numpy as np

from . import files as F
from . import methods as M
from . import quant as Q
from . import st
from .gguf_export import (NORM_PLUS_ONE, PERMUTE_QK, SUPPORTED, _gguf, _qk_perm, llama_cpp_dir)
from .hfout import f32_to_bf16

SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
CHUNK = 1 << 18              # weights rounded at a time, on each core
KEEP = 1 << 23               # keep the grid of tensors up to this many weights in memory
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
        self.gguf, self.qtype, self.shape = gguf, qtype, tuple(shape)
        self.raw = raw.reshape(self.shape[0], -1)
        self.known = qtype.name in KINDS
        self.parts = Q.pieces(self.shape, CHUNK)
        self.cache = {}

    def _deq(self, raw):
        """gguf's own reading takes 16 rows at a time, which is mostly Python, and threads wait
        for each other there. All of a piece as one long row gives the same."""
        raw = np.asarray(raw)
        read = lambda x: self.gguf.quants.dequantize(x.reshape(-1), self.qtype)
        rows = max(1, CHUNK // self.shape[1])
        if len(raw) <= rows:
            return read(raw).astype(np.float32, copy=False)
        out = np.empty((len(raw), self.shape[1]), np.float32)
        for i in range(0, len(raw), rows):
            out[i:i + rows] = read(raw[i:i + rows]).reshape(-1, self.shape[1])
        return out

    def rows(self, p: slice) -> np.ndarray:
        """The file's values of some rows."""
        levels = self.cache.get((p.start, p.stop))
        return levels[0] if levels else self._deq(self.raw[p]).reshape(-1, self.shape[1])

    def values(self) -> np.ndarray:
        return self.rows(slice(None))

    def moved_rows(self, p: slice, x: np.ndarray) -> np.ndarray:
        """The file's values of some rows minus x rounded on the same grid: 0 where x
        rounds to the code in the file."""
        key = p.start, p.stop
        levels = self.cache.get(key) or self._levels(p.start, p.stop)
        if self.shape[0] * self.shape[1] <= KEEP:
            self.cache[key] = levels
        return self._moved(levels, x)

    def moved(self, x) -> np.ndarray:
        out = np.empty(self.shape, np.float32)
        _fill(self, out, lambda p, _: self.moved_rows(p, x[p]))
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


def _fill(g: Grid, out: np.ndarray, rows) -> float:
    """out[p] = rows(p, out[p]) for all of the rows. Returns the sum of their sizes."""
    def one(p):
        out[p] = rows(p, out[p])
        return _size(out[p])

    return sum(Q.each(one, g.parts))


def _more(g: Grid, one, two) -> bool:
    """Is matrix one larger than matrix two (Σ squares)? Given as functions of rows."""
    def squares(p):
        a, b = one(p), two(p)
        return float(np.vdot(a, a)), float(np.vdot(b, b))

    a, b = map(sum, zip(*Q.each(squares, g.parts)))
    return a > b


def low_rank_change(g: Grid, w, d: np.ndarray, total: float, opt: M.Options):
    """The low-rank part of the change that stands out from the rounding, as factors
    (U·s, Vt) or None, and how much of what moved it leaves unexplained (1: all of it).
    d: g.moved(w), which is overwritten: the only matrix there is room for. total: its size.

    Rounding noise has no structure, so its largest singular value is that of the same
    noise with random signs. What stands out of it is the change's; with that taken into
    account less has moved, so there is less noise, and more stands out: a few rounds."""
    rng = np.random.default_rng(opt.seed)
    most = min(opt.max_rank, min(g.shape) // 4)
    noise = lambda p, d: g.rows(p) - w[p] - d         # the base's own rounding on this grid
    # a large change: it shows better in all of the difference
    first = _more(g, lambda p: d[p], lambda p: noise(p, d[p]))
    best, left, buf = None, 1.0, d
    for i in range(ROUNDS):
        # buf is what moved and is not explained yet
        if first and i == 0:
            _fill(g, buf, noise)
        else:
            for p in g.parts:
                buf[p] *= rng.choice(np.array([-1, 1], np.float32), buf[p].shape)
        top = M.top_singular(buf, 1, opt.seed)[1][0]
        if first and i == 0:
            _fill(g, buf, lambda p, _: g.rows(p) - w[p])
        elif best is None:
            _fill(g, buf, lambda p, _: g.moved_rows(p, w[p]))
        else:                                         # with what is explained already
            np.matmul(*best, out=buf)
            _fill(g, buf, lambda p, low: low + g.moved_rows(p, w[p] + low))
        u, s, vt = M.top_singular(buf, most + 1, opt.seed)
        k = int((s > 1.1 * top).sum())
        if not 1 <= k <= most:
            break
        new = u[:, :k] * s[:k], vt[:k]
        np.matmul(*new, out=buf)
        now = _fill(g, buf, lambda p, low: g.moved_rows(p, w[p] + low)) / total
        if now >= left:
            break
        done = now > 0.8 * left or now < 0.02
        best, left = new, now
        if done:
            break
    return best, left


def changes(g: Grid, w, opt: M.Options | None = None, whole: bool = False) -> st.Rows | None:
    """The fine-tune's weights, from their rounded copy and the base's weights w (an fp32
    matrix or st.Rows); None if they are the base's. Rows are best asked for in g.parts.

    For a delta, weights that can't be told from the base's keep its values, which costs
    nothing to store. whole: for a model on its own, take the file's values where the
    change is larger than the rounding, as they have less noise there."""
    if not g.known:
        return st.Rows(g.shape, g.rows)
    opt = opt or M.Options()
    moved = lambda p: g.moved_rows(p, w[p])
    buf, lock = None, threading.Lock()

    def look(p):
        nonlocal buf
        x = moved(p)
        size = _size(x)
        if size != 0:
            with lock:                                # room is made once something changed
                buf = np.zeros(g.shape, np.float32) if buf is None else buf
            buf[p] = x
        return size

    total = sum(Q.each(look, g.parts))
    if buf is None:
        return None
    rounding = lambda p: g.rows(p) - w[p] - moved(p)
    low, left = low_rank_change(g, w, buf, total, opt)
    if low is None:
        del buf
        if whole and _more(g, moved, rounding):
            return st.Rows(g.shape, g.rows)
        return st.Rows(g.shape, lambda p: w[p] + moved(p))
    # a fine-tune saved in 16 bits was rounded once more, which leaves a little too
    np.matmul(*low, out=buf)
    left = min(left, _fill(g, buf, lambda p, x: g.moved_rows(p, _bf16(w[p] + x))) / total)
    del buf
    us, vt = low
    known = lambda p: w[p] + us[p] @ vt
    if left <= 1 - EXPLAINED:
        return st.Rows(g.shape, known)
    if whole and _more(g, lambda p: g.moved_rows(p, known(p)), rounding):
        return st.Rows(g.shape, g.rows)

    def rows(p):
        x = known(p)
        return x + g.moved_rows(p, x)

    return st.Rows(g.shape, rows)


def estimate(g: Grid, w: np.ndarray, opt: M.Options | None = None, whole: bool = False):
    """changes() as an array."""
    r = changes(g, w, opt, whole)
    if r is None:
        return w
    out = np.empty(g.shape, np.float32)
    _fill(g, out, lambda p, _: r[p])
    return out


def _bf16(x: np.ndarray) -> np.ndarray:
    return (f32_to_bf16(x).astype(np.uint32) << 16).view(np.float32).reshape(x.shape)


# ---------------------------------------------------------------- the file

# The header is read here and not with gguf.GGUFReader, which keeps several objects for
# every word of the vocabulary: half a GB and 6 seconds for Qwen's.
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q",
           11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
UNUSED = ("tokenizer.ggml.merges", "tokenizer.ggml.scores")     # long, and not needed


@dataclass
class Stored:
    """A tensor in a GGUF file. shape: as written there, the row length first."""
    name: str
    shape: tuple
    tensor_type: object
    data: np.ndarray


def _header(path: str, gguf, types: dict | None = None) -> tuple[dict, list[Stored]]:
    """A GGUF file's settings and tensors (their data stays on the disk).
    types: gets the type of each setting, and that of an array's values; nothing is left out."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        def take(n):
            if n > size:
                raise ValueError(f"{n} bytes expected in a file of {size}")
            b = f.read(n)
            if len(b) != n:
                raise ValueError("it ends too early")
            return b

        def scalar(form):
            return struct.unpack(form, take(struct.calcsize(form)))[0]

        def text(keep=True):
            b = take(scalar("<Q"))
            return b.decode("utf-8", "replace") if keep else None

        def value(kind, keep=True):
            if kind == STRING:
                return text(keep)
            if kind != ARRAY:
                return scalar(SCALARS[kind])
            of, n = scalar("<I"), scalar("<Q")
            if of in SCALARS:
                return np.frombuffer(take(n * struct.calcsize(SCALARS[of])), SCALARS[of]).tolist()
            out = []
            for _ in range(n):                       # ends with the file at the latest
                v = value(of, keep)
                if keep:
                    out.append(v)
            return out

        take(4)
        version = scalar("<I")
        if version not in (2, 3):
            raise ValueError(f"version {version}" if version < 1 << 16 else "big-endian")
        count, settings, infos = scalar("<Q"), {}, []
        for _ in range(scalar("<Q")):
            k, kind = text(), scalar("<I")
            keep = types is not None or k not in UNUSED
            if types is not None:
                here = f.tell()
                types[k] = kind, scalar("<I") if kind == ARRAY else None
                f.seek(here)
            v = value(kind, keep)
            if keep:
                settings[k] = v
        for _ in range(count):
            name, dims = text(), scalar("<I")
            if not 1 <= dims <= 4:
                raise ValueError(f"{name} has {dims} dimensions")
            infos.append((name, struct.unpack(f"<{dims}Q", take(8 * dims)), scalar("<I"),
                          scalar("<Q")))
        align = settings.get("general.alignment", 32)
        if not isinstance(align, int) or align < 1:
            raise ValueError(f"alignment {align}")
        start = -(-f.tell() // align) * align
    whole, out = np.memmap(path, np.uint8, "r"), []
    for name, shape, kind, at in infos:
        kind = gguf.GGMLQuantizationType(kind)
        per, each = gguf.GGML_QUANT_SIZES[kind]
        n = math.prod(shape)
        if shape[0] % per or n < 1:
            raise ValueError(f"{name}: {list(shape)} values of type {kind.name}")
        end = start + at + n // per * each
        if end > size:
            raise ValueError(f"it ends before {name}")
        out.append(Stored(name, shape, kind, whole[start + at:end]))
    return settings, out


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
                kv, tensors = _header(p, self.gguf)
                self.tensors.update((t.name, t) for t in tensors)
            except (ValueError, KeyError, OverflowError, MemoryError, RecursionError) as e:
                raise ValueError(f"{p}: damaged or incomplete GGUF file ({e})") from None
            self.kv = {**kv, **self.kv}
        self.arch = self.get("general.architecture")
        if self.arch not in SUPPORTED:
            raise ValueError(f"{self.name} is a {self.arch} model; deltapack reads GGUF files of "
                             f"{', '.join(sorted(SUPPORTED))} models so far")

    def get(self, key: str, default=None):
        return self.kv.get(key.replace("{arch}", getattr(self, "arch", "")), default)

    def shape(self, name: str) -> tuple:
        """As in the model: llama.cpp also writes a matrix as [1, 1, rows, columns]."""
        shape = [int(x) for x in reversed(self.tensors[name].shape)]
        while len(shape) > 1 and shape[0] == 1:
            del shape[0]
        return tuple(shape)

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
        self._here = threading.local()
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

    @property
    def kept(self) -> dict:
        """The last tensors this thread computed."""
        if not hasattr(self._here, "kept"):
            self._here.kept = {}
        return self._here.kept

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

    def _order(self, n: str):
        """Where the file's rows are in the model, if not at the same place."""
        r = self.r
        if r.arch in PERMUTE_QK:
            heads = r.get("{arch}.attention.head_count")
            if re.search(r"self_attn\.q_proj\.(weight|bias)$", n):
                return _qk_perm(self.shapes[n][0], heads)
            if re.search(r"self_attn\.k_proj\.(weight|bias)$", n):
                return _qk_perm(self.shapes[n][0], r.get("{arch}.attention.head_count_kv", heads))
        return None

    def _tensor(self, n: str, t) -> np.ndarray:
        """The tensor as it is stored. t: the base's, or None if it isn't at hand."""
        (dt, shape), r = self.entries[n][:2], self.r
        grid, order = r.grid(self.names_[n]), self._order(n)
        one = np.float32(r.arch in NORM_PLUS_ONE and n.endswith("norm.weight"))
        if len(shape) == 1:                          # one column, its values the rows
            values = grid.values().reshape(-1, 1)
            grid, rows = None, lambda p: values[p]
        else:
            rows = grid.rows
        have = r.shape(self.names_[n])[0]
        size = have, int(np.prod(shape[1:], dtype=np.int64))
        w = None
        if t is not None:
            own = st.rows(t)
            w = own if order is None else st.Rows(own.shape, lambda p: own[order[p]])
        kind = r.tensors[self.names_[n]].tensor_type.name
        common = have if w is None else min(have, len(w))
        parts = Q.pieces((common, size[1]))
        if w is None:
            read = lambda p: rows(p) - one
        elif grid is None or kind in PLAIN:
            stored = {"F16": lambda x: x.astype(np.float16).astype(np.float32),
                      "BF16": _bf16}.get(kind, lambda x: x)

            def read(p):
                x, y = w[p], rows(p)
                return np.where(stored((x + one).astype(np.float32)) == y, x, y - one)
        else:
            if common < have:
                grid = Grid(r.gguf, grid.raw[:common], grid.qtype, (common, size[1]))
            found = changes(grid, w, self.opt, self.whole)
            read, parts = (w if found is None else found).read, grid.parts
            if found is None and tuple(t.shape) == shape:
                return t.array                       # not even rounded again
        out = np.empty((shape[0], size[1]), st._NP[dt])
        store = f32_to_bf16 if dt == "BF16" else lambda x: x

        def put(p):
            x = read(p)
            out[p if order is None else order[p]] = store(x)
            return w is not None and np.array_equal(x, w[p])

        same = all(Q.each(put, parts))
        for p in Q.pieces((shape[0] - common, size[1])):     # new rows, or padding left out
            p = slice(p.start + common, p.stop + common)
            out[p] = store(rows(p) if have > common else w[p])
        if same and t is not None and tuple(t.shape) == shape:
            return t.array
        return out.reshape(shape)

    def get(self, n: str) -> st.TensorRef:
        if n not in self.kept:
            dt, shape = self.entries[n][:2]
            size = int(np.prod(shape, dtype=np.int64))
            while self.kept and (len(self.kept) > 1 or size + sum(
                    x.array.size for x in self.kept.values()) > KEEP):
                self.kept.pop(next(iter(self.kept)))
            t = self.source(n)
            if self.names_[n] is None or (t is not None and t.dtype not in st.FLOAT_DTYPES):
                if t is None:
                    raise ValueError(f"{self.r.name} has no {n}, and the base's isn't at hand")
                self.kept[n] = t
                return t
            self.kept[n] = st.TensorRef(n, dt, tuple(shape), self._tensor(n, t))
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
