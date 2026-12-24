"""`deltapack serve`: hot swapping gives the same model as loading it, and the
OpenAI-style endpoints answer (tiny Llama + word-level tokenizer, offline)."""
import json
import threading
import urllib.error
import urllib.request

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import deltapack as dp  # noqa: E402
from deltapack import serve as S  # noqa: E402

WORDS = "hello world how are you today the a cat dog sat on mat what is your name".split()


def _model(path, seed, tweak=None):
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {w: i for i, w in enumerate(["<unk>", "<s>", "</s>", ":", "user", "assistant",
                                         "system"] + WORDS)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>",
                                               bos_token="<s>", eos_token="</s>")
    tok.chat_template = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} "
                         "{% endfor %}assistant :")
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, tie_word_embeddings=False,
                                   bos_token_id=1, eos_token_id=2,
                                   architectures=["LlamaForCausalLM"])
    torch.manual_seed(seed)
    m = transformers.LlamaForCausalLM(cfg)
    if tweak:
        with torch.no_grad():
            tweak(m)
    m.save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def packs(tmp_path_factory):
    t = tmp_path_factory.mktemp("serve")
    b = _model(t / "B", 0)

    def ft(m):                       # a fine-tune: bigger changes to a few layers
        g = torch.Generator().manual_seed(1)
        for n, p in m.named_parameters():
            if "layers.1" in n or n == "lm_head.weight":
                p.add_(torch.randn(p.shape, generator=g) * p.std() * 0.5)
    f = _model(t / "F", 0, ft)
    base = dp.base(b, str(t / "b.mbp"), quiet=True)
    delta = dp.make(base, f, str(t / "f.mdp"), method="grid4", quiet=True)
    return base, delta


def _greedy(model, ids, n=8):
    x = torch.tensor([ids])
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n,
                         do_sample=False, pad_token_id=2, eos_token_id=None)
    return out[0, len(ids):].tolist()


def test_swapping_matches_loading(packs):
    base, delta = packs
    srv = S.Server(base, [f"ft={delta}"], device="cpu", quiet=True)
    ids = srv.chat_ids("base", [{"role": "user", "content": "hello how are you"}])
    want_b = _greedy(dp.load(base, device="cpu")[0], ids)
    want_f = _greedy(dp.load(base, delta, device="cpu")[0], ids)
    assert want_b != want_f
    for name, want in (("ft", want_f), ("base", want_b), ("ft", want_f), ("base", want_b)):
        srv.activate(name)
        assert _greedy(srv.model, ids) == want, name
    sd_load = dp.load(base, delta, device="cpu")[0].state_dict()
    srv.activate("ft")
    for n, p in srv.model.state_dict().items():
        assert torch.equal(p, sd_load[n]), n


def test_model_names():
    assert S.parse_model("x/abl.mdp") == ("abl", ["x/abl.mdp"])
    assert S.parse_model("chat=i.mdp,a.mdp") == ("chat", ["i.mdp", "a.mdp"])
    with pytest.raises(ValueError):
        S.parse_model("x=")


@pytest.fixture(scope="module")
def url(packs):
    from http.server import ThreadingHTTPServer
    base, delta = packs
    srv = S.Server(base, [f"ft={delta}"], device="cpu", quiet=True)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(srv, api_key="k"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _call(url, path, body=None, key="k"):
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_endpoints(url):
    st, body = _call(url, "/v1/models")
    assert st == 200 and [m["id"] for m in json.loads(body)["data"]] == ["base", "ft"]
    assert _call(url, "/v1/models", key="wrong")[0] == 401
    msgs = [{"role": "user", "content": "hello how are you"}]
    texts = {}
    for name in ("ft", "base", "ft"):
        st, body = _call(url, "/v1/chat/completions",
                         {"model": name, "messages": msgs, "max_tokens": 6, "temperature": 0})
        r = json.loads(body)
        assert st == 200, body
        assert r["object"] == "chat.completion" and r["model"] == name
        assert r["usage"]["completion_tokens"] <= 6
        assert r["choices"][0]["finish_reason"] in ("stop", "length")
        texts.setdefault(name, r["choices"][0]["message"]["content"])
        assert texts[name] == r["choices"][0]["message"]["content"]      # greedy: same again
    # streaming gives the same text, in chunks, then [DONE]
    st, body = _call(url, "/v1/chat/completions", {"model": "ft", "messages": msgs,
                                                   "max_tokens": 6, "temperature": 0,
                                                   "stream": True})
    events = [ln[6:] for ln in body.split("\n") if ln.startswith("data: ")]
    assert st == 200 and events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert streamed.strip() == texts["ft"].strip()
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length") and "usage" in chunks[-1]
    st, body = _call(url, "/v1/completions", {"model": "base", "prompt": "the cat",
                                              "max_tokens": 4, "temperature": 0})
    assert st == 200 and json.loads(body)["object"] == "text_completion"
    st, body = _call(url, "/v1/chat/completions", {"model": "nope", "messages": msgs})
    assert st == 404 and "unknown model" in json.loads(body)["error"]["message"]
    assert _call(url, "/v1/chat/completions", {"model": "ft", "messages": []})[0] == 400


def _post(url, body, key="k"):
    st, text = _call(url, "/v1/chat/completions", body, key)
    return st, json.loads(text)


def test_strength_per_request(url):
    msgs = [{"role": "user", "content": "the cat sat on"}]
    ask = {"messages": msgs, "max_tokens": 6, "temperature": 0}
    texts = {}
    for name, s in (("base", None), ("ft", None), ("ft", 0.0), ("ft", 1.0), ("ft", 0.5)):
        body = dict(ask, model=name, **({} if s is None else {"strength": s}))
        st, r = _post(url, body)
        assert st == 200, r
        texts[(name, s)] = r["choices"][0]["message"]["content"]
    assert texts[("ft", 0.0)] == texts[("base", None)]       # strength 0: the base model
    assert texts[("ft", 1.0)] == texts[("ft", None)]         # strength 1: as made
    st, r = _post(url, dict(ask, model="base", strength=0.5))
    assert st == 400 and "strength needs a delta" in r["error"]["message"]
    st, r = _post(url, dict(ask, model="ft", strength="lots"))
    assert st == 400 and "strength must be a number" in r["error"]["message"]


def test_chat_page_needs_no_key(url):
    with urllib.request.urlopen(url + "/", timeout=30) as r:
        page = r.read().decode()
        assert r.status == 200 and r.headers["Content-Type"].startswith("text/html")
    assert "<title>deltapack chat</title>" in page and "/v1/chat/completions" in page
    st, body = _call(url, "/v1/models")
    assert [m["deltapack"]["delta"] for m in json.loads(body)["data"]] == [False, True]


def test_stopping_frees_the_server_and_cap(packs):
    from http.server import ThreadingHTTPServer
    base, delta = packs
    srv = S.Server(None, [delta], device="cpu", quiet=True)     # the base is found by itself
    assert list(srv.views) == ["base", "f"]
    calls = []

    def gone(piece):
        calls.append(piece)
        raise BrokenPipeError("client left")
    ids = srv.chat_ids("f", [{"role": "user", "content": "hello"}])
    with pytest.raises(BrokenPipeError):
        srv.generate("f", ids, 400, 1.0, 1.0, [], stream_cb=gone)
    assert len(calls) == 1 and not srv.lock.locked()
    text, _, n, _ = srv.generate("f", ids, 3, 0.0, 1.0, [])
    assert n <= 3
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(srv, max_tokens_cap=2))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        u = f"http://127.0.0.1:{httpd.server_address[1]}"
        st, r = _post(u, {"model": "f", "messages": [{"role": "user", "content": "hello"}],
                          "max_tokens": 50, "temperature": 0}, key=None)
        assert st == 200 and r["usage"]["completion_tokens"] <= 2
        st, body = _call(u, "/v1/models", key=None)
        assert json.loads(body)["data"][0]["deltapack"]["max_tokens"] == 2
    finally:
        httpd.shutdown()


def test_the_given_base_is_used_wherever_the_delta_is(packs, tmp_path, monkeypatch):
    """`serve base.mbp other-folder/x.mdp`, from a third folder."""
    base, delta = packs
    apart = tmp_path / "apart"
    apart.mkdir()
    (apart / "x.mdp").write_bytes(open(delta, "rb").read())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(S.hub, "cached_packs", lambda: [])
    srv = S.Server(base, [str(apart / "x.mdp")], device="cpu", quiet=True)
    assert set(srv.views) == {"base", "x"}
    srv = S.Server(None, [f"mine={base}", f"y={apart / 'x.mdp'}"], device="cpu", quiet=True)
    assert set(srv.views) == {"mine", "y"}


def test_one_server_one_base(packs, tmp_path):
    base, delta = packs
    other = dp.base(_model(tmp_path / "O", 5), str(tmp_path / "o.mbp"), quiet=True)
    with pytest.raises(ValueError, match="different base packs"):
        S.Server(other, [delta], device="cpu", quiet=True)
