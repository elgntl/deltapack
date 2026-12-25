"""What people see while deltapack works: which step, how far, how long still; in a terminal, in
a log and in a notebook. It always moves, never goes back, and quiet means quiet."""
import io
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import deltapack as dp
from deltapack import cli, hw, pack as P, st, status, ui, work


class Screen(io.StringIO):
    encoding = "utf-8"

    def __init__(self, tty):
        super().__init__()
        self.tty = tty

    def isatty(self):
        return self.tty


class Seen:
    """Anything with step() and move() can follow the work."""

    def __init__(self):
        self.steps, self.lock = [], threading.Lock()

    def step(self, title, total=None):
        self.steps.append((title, total, []))

    def move(self, done, text=""):
        with self.lock:
            self.steps[-1][2].append((done, text))


@pytest.fixture(params=[1, 4])
def threads(request, monkeypatch):
    monkeypatch.setattr(hw, "threads", lambda: request.param)


def test_progress_moves_within_a_tensor(threads):
    seen = Seen()
    track = status.Track(seen, "Working", {"big": 900, "small": 100})

    def fn(name):
        with track.on(name):
            work.at("reading", 0.2)
            work.each(lambda x: work.each(lambda y: y, range(3)), range(10))
            work.at("writing", 1.0)
            work.each(lambda x: x, range(4))
        return name
    work.in_order(fn, ["big", "small"], lambda n: None)
    title, total, moves = seen.steps[0]
    done = [d for d, _ in moves]
    assert (title, total) == ("Working", 1000)
    assert done == sorted(done) and done[-1] == pytest.approx(1000)
    assert len({round(d) for d in done}) > 14                # not only 0, 900 and 1000
    assert {t for _, t in moves} >= {"big: reading", "big: writing"}


def test_a_skipped_stage_does_not_go_back():
    seen = Seen()
    track = status.Track(seen, "Working", {"a": 100})
    with track.on("a"):
        work.at("one", 0.6)
        work.each(lambda x: x, range(3))
        work.at("two", 0.3)                                   # an earlier stage, done again
        work.each(lambda x: x, range(3))
    done = [d for d, _ in seen.steps[0][2]]
    assert done == sorted(done) and done[-1] == 100


def test_a_plain_function_is_still_called_before_each_tensor(threads, tmp_path, pair):
    calls = []
    dp.pack.pack_base(pair[0], str(tmp_path / "b.mbp"), 32,
                      progress=lambda i, n, name: calls.append((i, n, name)))
    assert [c[0] for c in calls] == list(range(6)) and {c[1] for c in calls} == {6}
    assert sorted(c[2] for c in calls) == [c for c in sorted(pair[2])]


def until(seen, seconds=30):
    """Waits for it: how soon a thread gets its turn differs between computers."""
    end = time.time() + seconds
    while not seen():
        assert time.time() < end, "it never came"
        time.sleep(0.001)


def lines(text):
    """What is left on the screen of a terminal."""
    out = []
    for line in text.split("\n"):
        shown = ""
        for part in line.split("\r"):
            shown = part + shown[len(part):]
        out.append(shown.rstrip())
    return out


def test_a_terminal_shows_every_step(monkeypatch):
    monkeypatch.setattr(ui, "TICK", 0.01)
    s = Screen(True)
    bar = ui.Steps(3, stream=s)
    bar.step("Getting the model")
    until(lambda: s.getvalue().count("\r") >= 3)
    bar.step("Making it", 1000)
    for i in range(0, 1001, 100):
        bar.move(i, "layer.0.weight: compressing")
        until(lambda: f" {i // 10}%" in s.getvalue())
    bar.note("something to know")
    bar.step("Saving")
    bar.done("out.mbp  1.0 MB")
    raw, shown = s.getvalue(), lines(s.getvalue())
    assert "[2/3] Making it" in raw and "50%" in raw and "layer.0.weight: compressing" in raw
    assert shown[0].startswith("deltapack ") and "core" in shown[0]
    assert [x[:9] for x in shown[1:5]] == ["[1/3] Get", "something", "[2/3] Mak", "[3/3] Sav"]
    assert shown[5].startswith("out.mbp  1.0 MB") and shown[6:] == [""]
    assert not any("compressing" in x or "%" in x for x in shown)


def test_the_clock_runs_even_if_nothing_is_reported(monkeypatch):
    """One long operation: the line still changes, so nobody thinks that it is stuck."""
    monkeypatch.setattr(ui, "TICK", 0.01)
    s = Screen(True)
    bar = ui.Steps(1, stream=s)
    bar.step("Thinking", 100)
    until(lambda: s.getvalue().count("\r") >= 5)
    bar.done()
    size = len(s.getvalue())
    time.sleep(0.05)
    assert len(s.getvalue()) == size                          # and stops with the work


def test_a_log_gets_a_line_now_and_then(monkeypatch):
    monkeypatch.setattr(ui, "TICK", 0.01)
    monkeypatch.setattr(ui, "LOG_EVERY", 0.04)
    s = Screen(False)
    bar = ui.Steps(2, stream=s)
    bar.step("Getting the model")
    bar.step("Making it", 1000)
    bar.move(300, "a: reading")
    begun = time.time()
    until(lambda: s.getvalue().count("a: reading") >= 2)
    bar.done("out.mbp")
    most = (time.time() - begun) / 0.04 + 1
    text = s.getvalue()
    assert "\r" not in text and "\x1b" not in text
    rows = text.splitlines()
    assert rows[1].startswith("[1/2] Getting the model") and rows[2].startswith("[2/2] Making it")
    assert 2 <= sum("30%" in r and "a: reading" in r for r in rows) <= most


def test_quiet_means_quiet():
    for tty in (True, False):
        s = Screen(tty)
        bar = ui.Steps(2, quiet=True, stream=s)
        bar.step("One", 10)
        bar.move(3, "x")
        bar.note("no")
        bar.done("yes")
        assert s.getvalue() == ""


def test_an_error_ends_the_line(monkeypatch):
    """The message begins on a line of its own, and the clock stops."""
    monkeypatch.setattr(ui, "TICK", 0.01)
    s = Screen(True)
    with pytest.raises(RuntimeError):
        with ui.Steps(1, stream=s) as bar:
            bar.step("Making it", 10)
            time.sleep(0.03)
            raise RuntimeError("no")
    assert lines(s.getvalue())[-1] == ""
    size = len(s.getvalue())
    time.sleep(0.05)
    assert len(s.getvalue()) == size


@pytest.mark.parametrize("width", [20, 40, 79, 200])
def test_the_line_fits_the_window(width, monkeypatch):
    monkeypatch.setattr(ui, "TICK", 0.005)
    monkeypatch.setattr(ui, "_width", lambda: width)
    s = Screen(True)
    bar = ui.Steps(2, stream=s)
    bar.step("Comparing with the base pack", 10**9)
    bar.move(10**8 * 5, "model.layers.27.mlp.down_proj.weight: compressing")
    until(lambda: s.getvalue().count("\r") >= 4)
    bar.done()
    for part in s.getvalue().split("\r"):
        if "Comparing" in part and "\n" not in part:
            assert len(part.replace("\x1b[K", "")) < width


@pytest.mark.parametrize("width", [60, 80, 120])
@pytest.mark.parametrize("total", [None, 5e9])
def test_a_long_title_leaves_room_for_what_moves(width, total, monkeypatch):
    """The names of two models fill a line: then there was nothing left to see but them."""
    monkeypatch.setattr(ui, "_width", lambda: width)
    s = Screen(True)
    go = ui.Steps(None, stream=s)
    go.step("Qwen2.5-0.5B-Instruct-abliterated-v3 on Qwen2.5-0.5B-Instruct-retrained: trying the "
            "ways to encode each tensor", total)
    go.begun -= 100
    go.move(2.5e9, "model.layers.3.mlp.up_proj.weight")
    go._draw()
    line = s.getvalue().split("\r")[-1].rstrip()
    go.done()
    assert len(line) < width and line.startswith("[1] Qwen2.5") and "each tensor  " in line, line
    assert "1:40" in line and (not total or "50%" in line and "━━━━" in line), line


def test_old_terminals_get_plain_letters(monkeypatch):
    monkeypatch.setattr(ui, "TICK", 0.005)
    s = Screen(True)
    s.encoding = "cp1252"
    bar = ui.Steps(1, stream=s)
    bar.step("Making it", 10)
    bar.move(5, "a")
    until(lambda: "50%" in s.getvalue())
    bar.done("ok")
    s.getvalue().replace("·", "").encode("ascii")


def test_time_left():
    assert ui.clock(5) == "0:05" and ui.clock(75.4) == "1:15" and ui.clock(3 * 3600 + 61) == "3:01:01"


STEPS = {"base": 2, "make": 3, "get": 2}


def test_the_commands_name_their_steps(tmp_path, pair, capfd, threads):
    base, ft = pair[0], pair[1]
    out = {k: str(tmp_path / k) for k in ("b.mbp", "d.mdp", "full")}
    dp.base(base, out["b.mbp"])
    dp.make(out["b.mbp"], ft, out["d.mdp"], base_weights=base)
    dp.get(out["b.mbp"], out["d.mdp"], out=out["full"])
    err = capfd.readouterr().err
    runs = err.split("deltapack ")[1:]
    assert len(runs) == 3
    for r in runs:
        nums = re.findall(r"^\[(\d+)/(\d+)\]", r, re.M)
        n = int(nums[0][1])
        assert n >= 2 and sorted({int(a) for a, _ in nums}) == list(range(1, n + 1)), r
        assert {int(b) for _, b in nums} == {n}
    assert out["d.mdp"] in runs[1]


def test_a_note_that_comes_too_late_is_dropped(monkeypatch):
    out = io.StringIO()
    with ui.Steps(1, stream=out) as go:
        go.step("Reading")
        go.note("in time")
        go.done("ready")
    go.note("too late")                               # the graphics card, after the last tensor
    assert "in time" in out.getvalue() and "too late" not in out.getvalue()


@pytest.fixture
def machine(monkeypatch):
    """What --threads and --device set is gone after the test."""
    monkeypatch.setattr(hw, "_threads", None)
    monkeypatch.setattr(hw, "_device", None)
    monkeypatch.delenv("DELTAPACK_THREADS", raising=False)
    monkeypatch.delenv("DELTAPACK_DEVICE", raising=False)


def test_threads_and_device_on_the_command_line(machine, tmp_path, pair, capfd):
    b, f = pair[:2]
    packs = [str(tmp_path / f"{n}.mbp") for n in range(3)]
    for out, n in zip(packs, "13"):
        assert cli.main(["base", b, "-o", out, "--threads", n, "--device", "cpu"]) == 0
        assert hw.threads() == int(n) and hw.wanted_device() == "cpu"
    if hw.cores() != 3:
        assert "3 threads used" in capfd.readouterr().err
    root = [st.SafeFile(p).metadata["root_sha256"] for p in packs[:2]]
    assert root[0] == root[1]
    for bad in (["--threads", "0"], ["--device", "gpu7"]):
        assert cli.main(["base", b, "-o", packs[2], *bad]) == 1
        assert bad[0] in capfd.readouterr().err
    assert cli.main(["get", packs[0], "-o", str(tmp_path / "m"), "--threads", "2"]) == 0
    assert hw.threads() == 2


def test_a_collection_names_the_part_it_is_at(tmp_path, pair, capfd):
    b, f = pair[:2]
    dp.collection([b, f], tmp_path / "c")
    err = capfd.readouterr().err
    heads = re.findall(r"^\[(\d+)\] (.+?)(?::? done in .*|: \d.*)?$", err, re.M)
    assert [int(n) for n, _ in heads] == sorted(int(n) for n, _ in heads)
    assert any(os.path.basename(f) + ": " in title for _, title in heads), err


def _numbers(err: str) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in re.findall(r"^\[(\d+)/(\d+)\]", err, re.M)]


@pytest.mark.parametrize("how", ["lora", "grid4", "no weights", "weights changed",
                                 "auto-v2", "auto-v3", "max_error", "max_kl", "full"])
def test_the_steps_add_up_whatever_make_finds(tmp_path, pair, capfd, monkeypatch, how):
    """The first line already says how many there will be."""
    from test_lora import _adapter
    base, ft = pair[:2]
    pack = str(tmp_path / "b.mbp")
    dp.base(base, pack, quiet=True)
    kw = {}
    if how == "lora":
        ft = _adapter(tmp_path / "adapter", {"layers.0.mlp.up.weight": (
            np.full((4, 128), 0.1), np.full((256, 4), 0.1))})
    elif how == "grid4":
        kw["method"] = "grid4"
    elif how == "weights changed":
        monkeypatch.setattr(dp.api, "_parent_weights", lambda parent: pair[1])
    elif how in ("auto-v2", "auto-v3", "full"):
        kw.update(method=how, base_weights=base)
    elif how == "max_error":
        kw.update(max_error=0.5)
    elif how == "max_kl":
        from deltapack import adaptive
        monkeypatch.setattr(adaptive, "_eval_inputs", lambda *a: None)
        monkeypatch.setattr(adaptive, "_evaluate", lambda *a: (0.0, 10))
        kw.update(max_kl=0.5, base_weights=base)
    capfd.readouterr()
    dp.make(pack, ft, str(tmp_path / "d.mdp"), **kw)
    err = capfd.readouterr().err
    seen = _numbers(err)
    assert len({total for _, total in seen}) == 1 and seen[-1][0] == seen[-1][1], err
    assert [n for n, _ in seen] == sorted({n for n, _ in seen}), err
    assert ("Starting PyTorch" in err) == (how == "max_kl")


def test_the_models_files_are_part_of_saving(tmp_path, pair):
    """A tokenizer of 10 MB takes a second: not while the bar stands at 100%."""
    folder = tmp_path / "m"
    folder.mkdir()
    st.write(str(folder / "model.safetensors"),
             pair[2])
    (folder / "tokenizer.json").write_text("{}")
    seen = Seen()
    P.pack_base(str(folder), str(tmp_path / "b.mbp"), progress=seen)
    title, _, moves = seen.steps[-1]
    assert title == "Saving" and any("tokenizer.json" in text for _, text in moves)


def test_chat_says_something_before_pytorch_loads():
    """`import torch` takes seconds, so it has to come after the first line."""
    code = ("import sys, deltapack.cli, deltapack.chat as chat\n"
            "def load(*a, **k):\n"
            "    sys.exit(7 if not {'torch', 'transformers'} & set(sys.modules) else 'too late')\n"
            "chat.load = load\n"
            "chat.run('base.mbp', [])")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 7
