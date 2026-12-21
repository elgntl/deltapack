import numpy as np
import pytest

from modeldelta import st


def bf16(x: np.ndarray):
    """fp32 -> bf16 bytes tuple for st.write (round to nearest even)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return ("BF16", x.shape, r.tobytes())


def make_base(rng):
    return {
        "embed.weight": rng.standard_normal((100, 128)).astype(np.float32) * 0.02,
        "layers.0.attn.q.weight": rng.standard_normal((128, 128)).astype(np.float32) * 0.05,
        "layers.0.mlp.up.weight": rng.standard_normal((256, 128)).astype(np.float32) * 0.05,
        "layers.0.mlp.down.weight": rng.standard_normal((128, 256)).astype(np.float32) * 0.05,
        "layers.0.norm.weight": np.ones(128, np.float32),
        "odd.weight": rng.standard_normal((16, 40)).astype(np.float32),  # 40 % 64 != 0
    }


def finetune_of(base, rng, lr=0.01, rank=4, vocab_grow=4):
    ft = {}
    for k, w in base.items():
        if w.ndim == 2 and k != "embed.weight":
            a = rng.standard_normal((w.shape[0], rank)).astype(np.float32)
            b = rng.standard_normal((rank, w.shape[1])).astype(np.float32)
            upd = a @ b
            upd *= lr * np.sqrt(np.mean(w ** 2)) / np.sqrt(np.mean(upd ** 2))
            ft[k] = w + upd
        else:
            ft[k] = w.copy()
    if vocab_grow:
        ft["embed.weight"] = np.concatenate(
            [base["embed.weight"], rng.standard_normal((vocab_grow, 128)).astype(np.float32) * 0.02])
    return ft


def save(path, tensors):
    st.write(str(path), {k: bf16(v) for k, v in tensors.items()})
    return str(path)


@pytest.fixture
def pair(tmp_path):
    rng = np.random.default_rng(0)
    base = make_base(rng)
    ft = finetune_of(base, rng, lr=0.3)
    return save(tmp_path / "base.safetensors", base), save(tmp_path / "ft.safetensors", ft), base, ft
