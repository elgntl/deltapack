"""The graphics card's kernels give what numpy gives, bit for bit. There is no card where the tests
run, so PyTorch does them on the CPU: the same operations, rounded by the same rules."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from deltapack import gpu, hw, pack as P, quant as Q, st

torch = pytest.importorskip("torch")


@pytest.fixture
def card():
    return gpu.Card(torch, "cpu")


@pytest.fixture
def use(monkeypatch):
    return lambda c: monkeypatch.setattr(gpu, "_state", c)


def test_every_kernel_is_like_numpy(card):
    card.check()
    assert gpu.card() is None                         # nobody else uses it meanwhile


def test_a_card_that_rounds_differently_is_not_used(card, monkeypatch):
    real = card.total
    monkeypatch.setattr(card, "total", lambda x: real(x.flip(-1)))     # another order
    with pytest.raises(RuntimeError, match="rounds differently"):
        card.check()


@pytest.mark.parametrize("dtype", ["F16", "BF16", "F32"])
@pytest.mark.parametrize("group", [8, 32, 64, 128])
def test_weights_as_they_are_stored(card, use, dtype, group):
    rng = np.random.default_rng(group)
    w = (0.02 * rng.standard_normal((40, 1280))).astype(np.float32)
    raw = {"F16": lambda: w.astype(np.float16), "F32": lambda: w,
           "BF16": lambda: (w.view(np.uint32) >> 16).astype(np.uint16)}[dtype]()
    rows = st.rows(st.TensorRef("x", dtype, raw.shape, raw))
    want = Q.quantize(rows, group)
    use(card)
    got = Q.quantize(rows, group)
    for a, b in zip(want, got):
        assert np.array_equal(a, b)


def test_what_the_card_leaves_to_the_cpu(card, use, monkeypatch):
    w = np.random.default_rng(1).standard_normal((8, 128)).astype(np.float32)
    calls = []
    real = card.run
    monkeypatch.setattr(card, "run", lambda k, s: calls.append(real(k, s)) or calls[-1])
    bad = w.copy()
    bad[3, 5] = np.nan
    use(card)
    with np.errstate(invalid="ignore"):
        Q.quantize(w, 32)
        assert calls.pop() is not None
        Q.quantize(bad, 32)
        assert calls.pop() is None                    # not finite
        Q.quantize(w[:, :126], 14)
        assert not calls                              # an odd group size: not even asked


def _quantize_with(card, use, fails: Exception | None, monkeypatch):
    w = np.random.default_rng(1).standard_normal((8, 128)).astype(np.float32)
    want = Q.quantize(w, 32)
    use(card)

    def fail(*a):
        raise fails
    with monkeypatch.context() as m:
        if fails:
            m.setattr(card, "quantize", fail)
        got = Q.quantize(w, 32)
    assert all(np.array_equal(a, b) for a, b in zip(want, got))


def test_a_card_that_fails_is_given_up(card, use, monkeypatch, capsys):
    _quantize_with(card, use, RuntimeError("CUDA error: device lost"), monkeypatch)
    assert gpu.card() is None
    assert "going on with the CPU" in capsys.readouterr().err


def test_too_little_memory_for_one_tensor(card, use, monkeypatch, capsys):
    full = torch.cuda.OutOfMemoryError("CUDA out of memory")
    _quantize_with(card, use, full, monkeypatch)
    assert gpu.card() is card                         # the next tensor may fit
    assert not capsys.readouterr().err
    for _ in range(gpu.TRIES):
        _quantize_with(card, use, full, monkeypatch)
    assert gpu.card() is None                         # but not for ever


def _pair(tmp_path):
    rng = np.random.default_rng(5)
    names = ["model.layers.0.a.weight", "model.layers.0.b.weight", "lm_head.weight", "norm.weight"]
    b = {n: (0.02 * rng.standard_normal((96, 128) if "norm" not in n else 128)).astype(np.float16)
         for n in names}
    f = {n: (w * (1 + 0.1 * rng.standard_normal(w.shape))).astype(np.float16) for n, w in b.items()}
    h = {n: (w * (1 + 0.05 * rng.standard_normal(w.shape))).astype(np.float16) for n, w in b.items()}
    for name, x in (("b", b), ("f", f), ("h", h)):
        (tmp_path / name).mkdir()
        st.write(str(tmp_path / name / "model.safetensors"), x)
    return [str(tmp_path / n) for n in "bfh"]


def test_the_files_are_the_same(card, use, tmp_path, monkeypatch):
    from deltapack import combine
    monkeypatch.setattr(P.time, "strftime", lambda *a: "2026-01-01T00:00:00Z")
    monkeypatch.setattr(combine.time, "strftime", lambda *a: "2026-01-01T00:00:00Z")
    b, f, h = _pair(tmp_path)
    kernels = set()

    def make(folder):
        folder.mkdir()
        base = str(folder / "b.mbp")
        P.pack_base(b, base)
        for name, ft in (("f", f), ("h", h)):
            P.pack_delta(base, ft, str(folder / f"{name}.mdp"), method="auto", base_weights=b)
        combine.merge(base, [str(folder / "f.mdp"), str(folder / "h.mdp")], str(folder / "m.mdp"),
                      strengths=[0.5, 0.25])
        return {x.name: x.read_bytes() for x in folder.iterdir()}

    want = make(tmp_path / "cpu")
    for k in ("quantize", "quantize8", "plan", "moved", "moved_codes", "merge_error", "merge_codes"):
        def spy(*a, k=k, real=getattr(card, k)):
            kernels.add(k)
            return real(*a)
        monkeypatch.setattr(card, k, spy)
    use(card)
    got = make(tmp_path / "card")
    assert want == got
    assert len(kernels) >= 5


# ---------- when it is used

@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(gpu, "_state", None)
    monkeypatch.setattr(gpu, "_loading", None)
    monkeypatch.setattr(hw, "_device", None)
    monkeypatch.delenv("DELTAPACK_DEVICE", raising=False)
    begun = []
    monkeypatch.setattr(gpu, "_begin", lambda device, note: begun.append(device))
    return begun


def test_a_small_model_stays_on_the_cpu(fresh, monkeypatch):
    monkeypatch.setattr(hw, "card", lambda: hw.Card("Tesla T4", 16 << 30))
    monkeypatch.setattr(hw, "threads", lambda: 4)
    gpu.start(1000)
    assert not fresh and gpu._state is None
    gpu.start(1e9)
    gpu._loading.join()
    assert fresh == ["cuda"]
    gpu.start(1e9)
    assert fresh == ["cuda"]                          # once is enough


def test_many_cores_need_the_card_less(fresh, monkeypatch):
    monkeypatch.setattr(hw, "card", lambda: hw.Card("Tesla T4", 16 << 30))
    monkeypatch.setattr(hw, "threads", lambda: 64)
    gpu.start(1e9)
    assert not fresh


def test_no_card_no_pytorch(fresh, monkeypatch):
    monkeypatch.setattr(hw, "card", lambda: None)
    gpu.start(1e12)
    assert not fresh


def test_the_cpu_if_asked_for(fresh, monkeypatch):
    monkeypatch.setattr(hw, "card", lambda: hw.Card("Tesla T4", 16 << 30))
    hw.set_device("cpu")
    gpu.start(1e12)
    assert not fresh


def test_asking_for_a_card_that_is_not_there(monkeypatch):
    monkeypatch.setattr(gpu, "_state", None)
    monkeypatch.setattr(hw, "_device", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    hw.set_device("cuda")
    notes = []
    with pytest.raises(ValueError, match="--device cuda: .*PyTorch"):
        gpu.start(10, SimpleNamespace(note=notes.append))
    assert gpu._state is None and not notes           # the error says it all


def test_without_the_card_the_work_goes_on(monkeypatch):
    monkeypatch.setattr(gpu, "_state", None)
    monkeypatch.setattr(hw, "_device", None)
    monkeypatch.setattr(hw, "card", lambda: hw.Card("Tesla T4", 16 << 30))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    notes = []
    gpu.start(1e12, SimpleNamespace(note=notes.append))
    gpu._loading.join()
    assert gpu.card() is None and len(notes) == 1
    assert "not using the graphics card" in notes[0]


def test_back_to_the_cpu(card, use, monkeypatch):
    """In a notebook the choice can change after the card was used."""
    use(card)
    assert gpu.card() is card
    monkeypatch.setenv("DELTAPACK_DEVICE", "cpu")
    assert gpu.card() is None
    monkeypatch.setenv("DELTAPACK_DEVICE", "auto")
    assert gpu.card() is card


@pytest.mark.parametrize("before", ["loading", False])
def test_asking_for_the_card_waits_or_tries_again(card, use, monkeypatch, before):
    """--device cuda after auto: no silent use of the CPU."""
    use(before)
    monkeypatch.setattr(hw, "_device", None)
    begun = []
    monkeypatch.setattr(gpu, "_begin", lambda device, note: begun.append(device) or "no driver")
    done = threading.Event()

    def load():
        done.wait(5)
        monkeypatch.setattr(gpu, "_state", card)
    loading = threading.Thread(target=load)
    monkeypatch.setattr(gpu, "_loading", loading if before else None)
    hw.set_device("cuda")
    if before:
        loading.start()
        threading.Timer(0.05, done.set).start()
        gpu.start(1)
        assert gpu.card() is card and not begun
    else:
        with pytest.raises(ValueError, match="no driver"):
            gpu.start(1)


def test_another_card(card, use, monkeypatch):
    use(card)
    monkeypatch.setattr(hw, "_device", None)
    begun = []
    monkeypatch.setattr(gpu, "_begin", lambda device, note: begun.append(device) or "")
    hw.set_device("cuda:1")
    gpu.start(1)
    assert begun == ["cuda:1"]
