"""The in-memory PyTorch path gives the same numbers as `get` (the files on disk)."""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import deltapack as dp  # noqa: E402
from deltapack import st  # noqa: E402
from deltapack import torch_backend as TB  # noqa: E402

from conftest import bf16, finetune_of, make_base  # noqa: E402


def _model(path, tensors):
    os.makedirs(path)
    st.write(str(path / "model.safetensors"),
             {k: v if isinstance(v, tuple) else bf16(v) for k, v in tensors.items()})
    (path / "config.json").write_text('{"model_type": "toy"}')
    return str(path)


@pytest.fixture
def chain(tmp_path, monkeypatch):
    rng = np.random.default_rng(4)
    B = make_base(rng)
    I = finetune_of(B, rng, lr=0.05, vocab_grow=0)
    B["position_ids"] = I["position_ids"] = ("I64", (1, 8), np.arange(8, dtype="<i8").tobytes())
    monkeypatch.chdir(tmp_path)
    b = dp.base(_model(tmp_path / "B", B), quiet=True)
    bw = str(tmp_path / "B")
    deltas = {}
    for method in ("grid4", "lowrank", "sign1", "auto"):
        deltas[method] = dp.make(b, _model(tmp_path / f"F-{method}", I), f"{method}.mdp",
                                 method=method, base_weights=bw, quiet=True)
    return tmp_path, b, deltas


def _files(folder):
    out = {}
    for n in os.listdir(folder):
        if n.endswith(".safetensors"):
            f = st.SafeFile(os.path.join(folder, n))
            for k in f.names():
                t = f.get(k)
                out[k] = (t.dtype, np.frombuffer(f.get_bytes(k), np.uint8))
    return out


@pytest.mark.parametrize("dtype", ["auto", "fp16", "bf16", "fp32"])
@pytest.mark.parametrize("which", [None, "grid4", "lowrank", "sign1", "auto"])
def test_same_bits_as_get(chain, dtype, which):
    t, b, deltas = chain
    args = (b,) if which is None else (b, deltas[which])
    out = str(t / f"out-{which}-{dtype}")
    dp.get(*args, out=out, dtype=dtype, quiet=True)
    want = _files(out)
    tdt = {"auto": None, "fp16": torch.float16, "bf16": torch.bfloat16,
           "fp32": torch.float32}[dtype]
    got = TB.state_dict(dp.open(*args, quiet=True), "cpu", tdt)
    assert sorted(got) == sorted(want)
    for n, x in got.items():
        dt, data = want[n]
        assert str(x.dtype).endswith(TB._TORCH[dt]), (n, x.dtype, dt)
        mine = x.contiguous().view(torch.uint8).reshape(-1).numpy() if x.dtype != torch.bool \
            else x.numpy().view(np.uint8).reshape(-1)
        assert np.array_equal(mine, data), n


def test_load_uses_no_temp_weights(chain, monkeypatch):
    # load() must not write the weights anywhere: export_folder is never called
    from deltapack import hfout
    monkeypatch.setattr(hfout, "export_folder", lambda *a, **k: pytest.fail("wrote weights"))
    t, b, deltas = chain
    sd = TB.state_dict(dp.open(b, deltas["auto"], quiet=True), "cpu", torch.float32)
    assert all(v.device.type == "cpu" for v in sd.values())
