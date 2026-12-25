"""The in-memory PyTorch path gives the same numbers as `get` (the files on disk)."""
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import deltapack as dp  # noqa: E402
from deltapack import hw, st  # noqa: E402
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


def _big_pack(tmp_path):
    """Tensors that PyTorch would work on with several threads."""
    rng = np.random.default_rng(0)
    B = {f"l.{i}.weight": rng.standard_normal((512, 512)).astype(np.float32) for i in range(8)}
    st.write(str(tmp_path / "b.st"), B)
    dp.base(str(tmp_path / "b.st"), str(tmp_path / "b.mbp"), quiet=True)
    return str(tmp_path / "b.mbp")


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_which_threads_use_pytorch_to_load(tmp_path, monkeypatch, device):
    """Several on the CPU, each without helpers of its own: these would stay, and then the model
    itself runs at half the speed. A card gets its work from one thread."""
    pack = _big_pack(tmp_path)
    monkeypatch.setattr(hw, "threads", lambda: 4)
    seen, was = set(), torch.from_numpy

    def from_numpy(a):
        seen.add((threading.current_thread(), torch.get_num_threads()))
        return was(a)
    monkeypatch.setattr(torch, "from_numpy", from_numpy)
    TB.state_dict(dp.open(pack, quiet=True), device)
    assert {n for _, n in seen} == {1}
    assert ({t for t, _ in seen} == {threading.current_thread()}) == (device != "cpu")


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="needs Linux")
def test_loading_leaves_no_threads_of_pytorch(tmp_path):
    code = ("import os, sys, torch, deltapack as dp\n"
            "from deltapack import hw, torch_backend as TB\n"
            "torch.set_num_threads(4); hw.threads = lambda: 4\n"
            "count = lambda: len(os.listdir('/proc/self/task'))\n"
            "x = torch.randn(2000, 2000); (x @ x).sum(); before = count()\n"
            "TB.state_dict(dp.open(sys.argv[1], quiet=True), 'cpu')\n"
            "print(count() - before)")
    r = subprocess.run([sys.executable, "-c", code, _big_pack(tmp_path)], capture_output=True,
                       text=True, check=True)
    assert int(r.stdout) <= 4, r.stdout                     # deltapack's own, which only wait


def test_loading_leaves_pytorch_as_it_was(tmp_path, monkeypatch):
    """One thread for PyTorch while others read, and afterwards as many as before, also when
    a pack is refused."""
    pack = _big_pack(tmp_path)
    before, during, was = torch.get_num_threads(), set(), torch.from_numpy

    def from_numpy(a):
        during.add(torch.get_num_threads())
        return was(a)
    monkeypatch.setattr(torch, "from_numpy", from_numpy)
    torch.set_num_threads(3)
    try:
        TB.state_dict(dp.open(pack, quiet=True), "cpu")
        assert during == {1} and torch.get_num_threads() == 3
        new = []                                   # such as those of `deltapack serve`
        t = threading.Thread(target=lambda: new.append(torch.get_num_threads()))
        t.start()
        t.join()
        assert new == [3]
        view = dp.open(pack, quiet=True)
        view.tensors["l.3.weight"]["sha256"] = "0" * 64
        with pytest.raises(dp.pack.IntegrityError):
            TB.state_dict(view, "cpu")
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)
