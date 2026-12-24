"""A pack answers with its model's own settings (generation_config.json): where to stop, above all.
Some models name the end of an answer only there, not in config.json."""
import json
import logging
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import deltapack as dp  # noqa: E402
from deltapack import chat, serve  # noqa: E402
from test_serve import _model  # noqa: E402

ASK = [{"role": "user", "content": "hello how are you"}]


def settings(folder, **kw):
    """Write the model's own settings file, or remove it."""
    path = os.path.join(folder, "generation_config.json")
    if kw:
        with open(path, "w") as f:
            json.dump(kw, f)
    elif os.path.exists(path):
        os.remove(path)
    return folder


def reply(model, tok, n, **kw):
    x = tok.apply_chat_template(ASK, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False,
                         temperature=None, top_p=None, top_k=None, pad_token_id=2, **kw)
    return out[0, x.shape[1]:].tolist()


@pytest.fixture
def notes():
    """What transformers logs meanwhile."""
    got = []
    h = logging.Handler()
    h.emit = lambda r: got.append(r.getMessage())
    log = logging.getLogger("transformers")
    log.addHandler(h)
    yield got
    log.removeHandler(h)


@pytest.fixture(scope="module")
def stops_early(tmp_path_factory):
    """A model that ends its answer with a word that config.json doesn't call a stop."""
    t = tmp_path_factory.mktemp("settings")
    b = _model(t / "B", 6)
    model, tok = dp.load(dp.base(settings(b), str(t / "without.mbp"), quiet=True), device="cpu")
    free = reply(model, tok, 30)
    end = next(i for i in range(30) if free[i] not in free[:i] and len(tok.decode(free[:i]).split()) > 1)
    assert len(tok.decode(free).split()) > len(tok.decode(free[:end + 1]).split())     # it would go on
    settings(b, eos_token_id=[2, free[end]], repetition_penalty=1.0, do_sample=True, top_k=9, max_length=512)
    base = dp.base(b, str(t / "b.mbp"), quiet=True)
    return {"folder": b, "tok": tok, "base": base, "reply": free[:end + 1], "text": tok.decode(free[:end + 1])}


def test_loading_a_pack_keeps_the_models_settings(stops_early):
    m = stops_early
    model, tok = dp.load(m["base"], device="cpu")
    want = transformers.AutoModelForCausalLM.from_pretrained(m["folder"]).generation_config
    assert model.generation_config.to_dict() == want.to_dict() and want.top_k == 9
    assert reply(model, tok, 30) == m["reply"]


def test_serve_stops_the_base_where_the_model_says(stops_early, notes):
    m = stops_early
    srv = serve.Server(m["base"], [], device="cpu", quiet=True)
    text, _, n, finish = srv.generate("base", srv.chat_ids("base", ASK), 30, 0.0, 1.0, [])
    assert (text, n, finish) == (m["text"], len(m["reply"]), "stop")
    assert not [x for x in notes if "max_length" in x], notes


def test_chat_stops_there_too_and_prints_only_the_answer(stops_early, capsys, notes):
    m = stops_early
    chat.run(m["base"], [], prompt="hello how are you", max_new_tokens=30, temperature=0, device="cpu")
    assert capsys.readouterr().out.splitlines()[1].split() == m["text"].split()
    assert not [x for x in notes if "max_length" in x], notes


def test_a_fine_tune_can_bring_its_own(stops_early, tmp_path):
    def ft(p):
        for n, w in p.named_parameters():
            if "layers.1" in n:
                w.add_(torch.randn(w.shape, generator=torch.Generator().manual_seed(1)) * w.std() * 0.5)
    base = stops_early["base"]
    own = settings(_model(tmp_path / "own", 6, ft), eos_token_id=[2, 11], repetition_penalty=1.3)
    same = settings(_model(tmp_path / "same", 6, ft))                     # says nothing: the base's hold
    own, same = (dp.make(base, f, str(tmp_path / f"{os.path.basename(f)}.mdp"), method="grid4", quiet=True)
                 for f in (own, same))
    got = dp.load(base, own, device="cpu")[0].generation_config
    assert got.eos_token_id == [2, 11] and got.repetition_penalty == 1.3
    srv = serve.Server(base, [f"own={base},{own}", f"same={base},{same}"], device="cpu", quiet=True)
    assert srv.toks["own"][1].eos_token_id == [2, 11]
    want = srv.toks["base"][1].eos_token_id
    assert want == dp.load(base, device="cpu")[0].generation_config.eos_token_id and len(want) == 2


def test_a_model_without_a_settings_file(tmp_path):
    b = settings(_model(tmp_path / "B", 0))
    model, _ = dp.load(dp.base(b, str(tmp_path / "b.mbp"), quiet=True), device="cpu")
    assert model.generation_config.eos_token_id == 2


def test_a_broken_settings_file_does_not_stop_loading(tmp_path):
    b = _model(tmp_path / "B", 0)
    with open(os.path.join(b, "generation_config.json"), "w") as f:
        f.write("{not json")
    model, _ = dp.load(dp.base(b, str(tmp_path / "b.mbp"), quiet=True), device="cpu")
    assert model.generation_config.eos_token_id == 2
