"""`deltapack doctor` reports, offline, and says how to fix what is missing."""
from deltapack import cli, doctor


def test_doctor_runs(capsys):
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("deltapack ") and "numpy" in out and "Ollama" in out


def test_doctor_says_how_to_fix(monkeypatch):
    real = doctor._version
    monkeypatch.setattr(doctor, "_version", lambda m: None if m in (
        "torch", "transformers", "sentencepiece") else real(m))
    monkeypatch.setenv("DELTAPACK_OLLAMA", "")
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    rows, fixes = doctor.report()
    marks = {what: mark for mark, what, _ in rows}
    assert marks["torch"] == "--" and marks["Ollama"] == "--" and marks["GGUF export"] == "--"
    assert any('"deltapack[torch]"' in f for f in fixes)
    assert any('"deltapack[gguf]"' in f for f in fixes)


def _card_row(monkeypatch, card, torch, on):
    monkeypatch.setattr(doctor.hw, "card", lambda: card)
    monkeypatch.setattr(doctor, "_torch", lambda: (torch, on))
    monkeypatch.setattr(doctor.sys, "platform", "linux")
    rows, fixes = doctor.report()
    return [(m, d) for m, what, d in rows if what == "graphics card"][0], fixes


def test_doctor_says_whether_the_graphics_card_is_used(monkeypatch):
    t4 = doctor.hw.Card("Tesla T4", 16 << 30)
    (mark, text), _ = _card_row(monkeypatch, None, "2.9", "CPU only")
    assert mark == "--" and "the CPU does the math" in text
    (mark, text), _ = _card_row(monkeypatch, t4, "2.9", "GPU: Tesla T4 (CUDA 12.8)")
    assert mark == "ok" and text.startswith("Tesla T4, 16 GB")
    (mark, text), _ = _card_row(monkeypatch, t4, "2.9", "CPU only")
    assert mark == "--" and "not used" in text and "pytorch.org" in text
    (mark, text), fixes = _card_row(monkeypatch, t4, None, "")
    assert mark == "--" and "not used" in text
    assert not any("whl/cpu" in f for f in fixes)          # never the CPU-only PyTorch
