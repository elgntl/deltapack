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
