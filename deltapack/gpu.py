"""The math of base, make and merge on an NVIDIA graphics card, with PyTorch.

The card gets the same steps as numpy in quant.py, and the files come out the same byte for
byte: every step is one operation in fp32, which both round alike (nothing is fused), and sums
are added up in the order that numpy uses. When the card is first used, all of it is compared
with numpy on made-up weights (`check`); if anything differs, the CPU does the work. It also
does what the card can't: weights that aren't finite, unusual group sizes, too little memory.

start() says how much work is coming. Loading PyTorch takes seconds, so with --device auto a
small model stays on the CPU, and for a large one the CPU begins while PyTorch loads."""
from __future__ import annotations

import threading

import numpy as np

from . import hw
from .work import here

WORTH = 1 << 27            # weights for each CPU core: with fewer, the CPU is done before
                           # PyTorch is loaded
NEED = 96                  # bytes on the card for each weight that a kernel works on
TRIES = 3                  # tensors that may not fit on the card before it is given up
_state = None              # None: not asked for yet; "loading"; a Card; False: no use
_lock = threading.Lock()
_trying = threading.local()          # .card: what this thread uses, whatever _state says
_loading: threading.Thread | None = None


class _Leave(Exception):
    """This is for the CPU."""


def start(work: float, progress=None) -> None:
    """`work` weights are about to be worked on. progress.note(text) tells the user whether the
    card does it."""
    global _state, _loading
    want = hw.wanted_device()
    if want == "cpu":
        return
    note = getattr(progress, "note", None) or (lambda text: None)
    if want == "auto":
        with _lock:
            if (_state is not None or work < WORTH * hw.threads() or hw.card() is None):
                return
            _state = "loading"

        def load():
            reason = _begin("cuda", note)
            if reason:
                note(f"note: not using the graphics card ({reason})")

        _loading = threading.Thread(target=load, name="cuda")
        _loading.start()
        return
    if _loading is not None:
        _loading.join()
    if isinstance(_state, Card) and want in ("cuda", str(_state.device)):
        return
    reason = _begin(want, note)
    if reason:
        _state = None
        raise ValueError(f"--device {want}: {reason}")


def _begin(device: str, note) -> str:
    """Get the card ready. Returns why it can't be used, or ""."""
    global _state
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("this PyTorch has no CUDA (see https://pytorch.org/get-started)"
                               if not torch.version.cuda else "PyTorch can't use the graphics card")
        card = Card(torch, device)
        card.check()
        name = torch.cuda.get_device_name(card.device)
    except Exception as e:                            # a driver that is too old, no memory, ...
        _state = False
        if isinstance(e, ModuleNotFoundError):
            return "PyTorch isn't installed: pip install 'deltapack[torch]'"
        text = (str(e).splitlines() or [""])[0]
        return text if isinstance(e, RuntimeError) and text else f"{type(e).__name__}: {text}"
    _state = card
    note(f"the math now runs on the graphics card ({name})")
    return ""


def card() -> "Card | None":
    """The graphics card, once it is ready to be used."""
    if hasattr(_trying, "card"):
        return _trying.card
    return _state if isinstance(_state, Card) and hw.wanted_device() != "cpu" else None


def run(kernel, shape, group: int):
    """[kernel(card, rows)] for all rows of a matrix, or None: then it's the CPU's turn."""
    c = card()
    if c is None or group % 8 or not 8 <= group <= 128:
        return None
    return c.run(kernel, shape)


class Card:
    """The kernels take rows `p` of numpy matrices and st.Rows, and write to numpy matrices."""

    def __init__(self, torch, device):
        self.t, self.device = torch, torch.device(device)
        self.turn = threading.BoundedSemaphore(2)     # one computes while another copies
        self.values = {}
        self.checking = False
        self.full = 0                                 # tensors that didn't fit

    # ---------- moving

    def size(self) -> int:
        """Weights at a time. Two kernels may run."""
        if self.device.type != "cuda":
            return 1 << 22
        cuda = self.t.cuda
        free = (cuda.mem_get_info(self.device)[0] + cuda.memory_reserved(self.device)
                - cuda.memory_allocated(self.device))
        return max(1 << 20, min(1 << 25, free // 3 // NEED))

    def run(self, kernel, shape):
        global _state
        from .quant import pieces
        item, out = here.item, []
        with self.turn:
            parts = pieces(shape, self.size())
            try:
                with self.t.inference_mode():
                    for k, p in enumerate(parts):
                        if here.stop is not None and here.stop.is_set():
                            return None
                        out.append(kernel(self, p))
                        if item is not None:
                            item.part(k + 1, len(parts))
            except _Leave:
                return None
            except RuntimeError as e:                 # out of memory, or the driver gave up
                if self.checking:
                    raise
                if isinstance(e, self.t.cuda.OutOfMemoryError):
                    self.full += 1
                    if self.full < TRIES:             # another program may have needed it
                        del e
                        self.t.cuda.empty_cache()
                        return None
                _state = False
                from .ui import info
                info(f"note: the graphics card stopped ({str(e).splitlines()[0][:100]}); "
                     "going on with the CPU")
                return None
        return out

    def up(self, a: np.ndarray):
        a = np.ascontiguousarray(a)
        return self.t.from_numpy(a if a.flags.writeable else a.copy()).to(self.device)

    def rows(self, w, p):
        """Rows of a matrix of weights, fp32. Half precision is widened on the card."""
        dtype, raw = getattr(w, "raw", None) or ("", None)
        if dtype == "F16":
            x = self.up(raw[p]).float()
        elif dtype == "BF16":
            x = self.up(raw[p].view(np.int16)).view(self.t.bfloat16).float()
        else:
            x = self.up(np.asarray(w[p], np.float32))
        if not bool(self.t.isfinite(x).all()):
            raise _Leave()
        return x

    def scale(self, s, p):
        """Rows of the scales, fp32."""
        x = self.up(np.asarray(s[p], np.float16)).float()
        if not bool(self.t.isfinite(x).all()):
            raise _Leave()
        return x

    def value(self, x: float):
        """An fp32 number on the card. PyTorch divides by a plain number by multiplying with
        its inverse, which rounds twice."""
        if x not in self.values:
            self.values[x] = self.t.tensor(np.float32(x), device=self.device)
        return self.values[x]

    # ---------- parts of kernels

    def total(self, x):
        """x.sum(-1) in fp32, as numpy adds up to 128 numbers: eight sums side by side, which
        are then added in pairs."""
        x = x.unflatten(-1, (x.shape[-1] // 8, 8))
        r = x[..., 0, :]
        for i in range(1, x.shape[-2]):
            r = r + x[..., i, :]
        r = r[..., 0::2] + r[..., 1::2]
        r = r[..., 0::2] + r[..., 1::2]
        return r[..., 0] + r[..., 1]

    def codes(self, g, s, low: int = -8, high: int = 7):
        return (g / s[..., None]).round().clamp(low, high)

    def error(self, g, s):
        e = self.codes(g, s) * s[..., None] - g
        return self.total(e * e)

    def half(self, s):
        """Scales as they are stored: fp16, 1 for a group of zeros. Returned as fp32."""
        s = s.half().float()
        return self.t.where(s == 0, self.value(1), s)

    def search(self, g):
        """quant._search: (scales, their errors)"""
        from .quant import SEARCH_DIVS
        a = g.abs()
        n = g.shape[-1]
        first = (a == a.amax(-1, keepdim=True)) * self.t.arange(n, 0, -1, device=self.device)
        ext = g.gather(-1, first.argmax(-1, keepdim=True))[..., 0]
        best = err = None
        for d in SEARCH_DIVS:
            s = self.half(ext / self.value(-d))
            e = self.error(g, s)
            if err is None:
                best, err = s, e
            else:
                better = e < err
                best, err = self.t.where(better, s, best), self.t.where(better, e, err)
        return best, err

    def groups(self, w, p, group):
        x = self.rows(w, p)
        return x.view(len(x), -1, group)

    def down(self, x, out, p):
        out[p] = x.reshape(out[p].shape).cpu().numpy()

    # ---------- kernels, one for each function in quant.py

    def quantize(self, w, q, s, group, p):
        g = self.groups(w, p, group)
        t, _ = self.search(g)
        self.down(t.half(), s, p)
        self.down(self.codes(g, t).to(self.t.int8), q, p)

    def scales(self, w, s, group, p):
        self.down(self.search(self.groups(w, p, group))[0].half(), s, p)

    def nearest(self, w, s, q, group, p):
        self.down(self.codes(self.groups(w, p, group), self.scale(s, p)).to(self.t.int8), q, p)

    def quantize8(self, w, q, s, group, p):
        g = self.groups(w, p, group)
        t = self.half(g.abs().amax(-1) / self.value(127))
        self.down(t.half(), s, p)
        self.down(self.codes(g, t, -127, 127).to(self.t.int8), q, p)

    def plan(self, w, sB, qB, esc, ratio, sF, limit, own, group, p):
        """The groups of quant.grid_plan: esc, and if they are asked for ratio and sF."""
        g, s = self.groups(w, p, group), self.scale(sB, p)
        out = ((g / s[..., None]).round().abs() > limit).any(-1)
        if ratio is not None:
            top = (self.up(qB[p]).view(g.shape).abs().amax(-1).float() if qB is not None
                   else self.value(7))
            base = top * s.abs()
            r = self.t.where(base > 0, g.abs().amax(-1) / base, self.value(1))
            self.down(r, ratio, p)
        if sF is not None:
            t, err = self.search(g)
            self.down(t.half(), sF, p)
            out |= err < self.value(own) * self.error(g, s)
        self.down(out, esc, p)

    def _place(self, b32, f32, qB, sB, esc, group, p):
        b, f = self.groups(b32, p, group), self.groups(f32, p, group)
        s = self.scale(sB, p)[..., None]
        q = self.up(qB[p]).view(b.shape)
        return b / s, q, (f != b) & ~self.up(esc[p])[..., None], b, f, s

    def moved(self, b32, f32, qB, sB, esc, stray, bins, group, p):
        """quant.moved_codes, how the changed weights sit: (counts, weights out of place)"""
        t = self.t
        x, q, moved, *_ = self._place(b32, f32, qB, sB, esc, group, p)
        e = x - q.float()
        inside = t.where(e > 0, q < 7, q > -8)
        off = moved & (e.abs() > self.value(stray)) & inside
        half = self.value(0.5)
        moved = moved & (e.abs() <= half)
        seen = t.zeros(bins, dtype=t.int64, device=self.device)
        for edge in (half - e)[moved & (q < 7)], (half + e)[moved & (q > -8)]:
            seen += t.bincount((edge * self.value(bins)).long().clamp(max=bins - 1), minlength=bins)
        return seen.cpu().numpy(), int(off.sum())

    def moved_codes(self, b32, f32, qB, sB, esc, smap, share, push, out, group, p):
        """quant.moved_codes, the codes."""
        t = self.t
        half = self.value(0.5)
        x, q, moved, b, f, s = self._place(b32, f32, qB, sB, esc, group, p)
        qf = q.float()
        e = x - qf
        past = (e.abs() > half) & t.where(e > 0, q < 7, q > -8)
        x = t.where(past, qf + e.clamp(-0.5, 0.5), x)
        way = (f - b) / s
        u = way.abs()
        whole = u.floor()
        part = u - whole
        far = self.interp(part, share)
        push = self.value(push)
        far = whole + t.minimum(t.maximum(far, part - push), part + push)
        c = t.where(moved, (x + t.copysign(far, way)).round().clamp(-8, 7), qf)
        mine = self.codes(f, self.scale(smap, p))
        self.down(t.where(self.up(esc[p])[..., None], mine, c).to(t.int8), out, p)

    def interp(self, x, share):
        """np.interp(x, share, 0..1 in equal steps), fp64 inside, as fp32."""
        t, n = self.t, len(share) - 1
        xp = self.up(share)
        fp = self.up(np.linspace(0, 1, n + 1))
        x = x.double()
        i = (t.searchsorted(xp, x, right=True) - 1).clamp(0, n)
        j = i.clamp(max=n - 1)
        x0, y0 = xp[j], fp[j]
        y = (fp[j + 1] - y0) / (xp[j + 1] - x0) * (x - x0) + y0
        y = t.where(x == x0, y0, y)                   # also where two places are one
        return t.where(i == n, fp[n], y).float()

    def merge_error(self, w, parts, smap, own, group, p):
        """quant.merged_codes: how far off the nearest codes are along each part."""
        s = self.scale(smap, p)[..., None]
        y = self.groups(w, p, group) / s
        e = (y.round() - y) * s
        mine = self.up(own[p]).bool()
        off, size = np.zeros((2, len(parts))), np.zeros((2, len(parts)))
        for i, part in enumerate(parts):
            x = self.groups(part, p, group)
            for total, v in ((off, e * x), (size, x * x)):
                v = v.double().sum(-1)
                total[1, i], total[0, i] = float(v[mine].sum()), float(v[~mine].sum())
        return off, size

    def merge_codes(self, w, smap, own, share, first, out, group, p):
        """quant.merged_codes, the codes. first: [how many values weren't whole so far]"""
        t = self.t
        y = self.groups(w, p, group) / self.scale(smap, p)[..., None]
        c = y.round()
        here_ = self.up(np.asarray(share)).view(-1)[self.up(own[p]).long()][..., None]
        # numpy compares with 1e-3 in fp32
        part = here_ & ((y - c).abs() > self.value(1e-3))
        v = y[part]
        low = v.floor()
        k = t.arange(first[0], first[0] + v.numel(), device=self.device)
        spot = ((k & 0xffffffff) * 2654435769 & 0xffffffff).float() / self.value(2.0 ** 32)
        c[part] = low + (spot < v - low).float()
        first[0] += v.numel()
        self.down(c.clamp(-8, 7).to(t.int8), out, p)

    # ---------- is it the same?

    def check(self) -> None:
        """Compare every kernel with numpy; RuntimeError if anything differs."""
        from . import quant as Q
        rng = np.random.default_rng(0)
        m, n, group = 64, 4096, 32
        size = 10.0 ** rng.uniform(-6, 1, (m, n // group))      # from tiny to large groups
        b = (rng.standard_normal((m, n)) * np.repeat(size, group, 1)).astype(np.float32)
        b[0, :group] = 0
        b[1] = np.round(b[1], 2)                                  # equal sizes, both signs
        f = np.where(rng.random((m, n)) < 0.7, b * (1 + 0.1 * rng.standard_normal((m, n))), b
                     ).astype(np.float32)
        f[2, :group], f[3] = 0, f[3] * 0.5
        half = f.astype(np.float16)

        def both(fn):
            _trying.card = self
            with_card = fn()
            _trying.card = None
            return with_card, fn()

        def same(what, pair):
            for x, y in zip(*pair):
                if np.asarray(x).tobytes() != np.asarray(y).tobytes():
                    raise RuntimeError(f"it rounds differently from the CPU ({what})")

        _trying.card, self.checking = None, True
        try:
            s, e = self.search(self.groups(f, slice(None), group))
            same("sums", ((s.cpu().numpy(), e.cpu().numpy()),
                          (lambda s, e: (s.astype(np.float32), e))(*Q._search(f, group))))
            for x in (b, half.astype(np.float32)):
                same("4 bits", both(lambda: Q.quantize(x, group)))
                same("8 bits", both(lambda: Q.quantize8(x)))
            qB, sB = Q.quantize(b, group)
            same("scales", both(lambda: Q.grid_plan(sB, f, group, qB=qB)))
            plan = Q.grid_plan(sB, f, group, qB=qB)
            same("nearest", both(lambda: (Q.nearest(f, plan[1], group),)))
            same("changes", both(lambda: (Q.moved_codes(b, f, qB, sB, plan, group),)))
            parts = [np.float32(0.25) * (f - b), np.float32(0.5) * (f - b)]
            own = rng.random(sB.shape) < 0.3
            w = Q.dequant(qB, sB, group).astype(np.float32) + parts[0] + parts[1]
            same("merge", both(lambda: (Q.merged_codes(w, parts, sB, plan, own, group),)))
        finally:
            del _trying.card
            self.checking = False
