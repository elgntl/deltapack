"""`deltapack serve`: an OpenAI-compatible server for one base pack and its deltas.

One copy of the model is in memory. Each delta (or chain of deltas) is a model
name; a request for another name swaps in only the tensors that differ, decoded
from the packs (and hash-checked) on the way. Requests run one at a time.

Endpoints: GET /v1/models, POST /v1/chat/completions, POST /v1/completions
(both with "stream": true), GET /health.
"""
from __future__ import annotations

import builtins
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import api
from . import torch_backend as TB
from .ui import info as say


def _levels(v):
    """The delta views of a chain, top first."""
    while hasattr(v, "dtensors"):
        yield v
        v = v.parent


def changed_names(v) -> set:
    out = set()
    for lv in _levels(v):
        out |= {n for n, e in lv.dtensors.items() if e["kind"] != "same"}
    return out


def parse_model(spec: str) -> tuple[str, list[str]]:
    """NAME=DELTA[,DELTA...] or DELTA -> (name, [delta refs])."""
    name, eq, refs = spec.partition("=")
    if not eq:
        name, refs = "", spec
    deltas = [r for r in refs.split(",") if r]
    if not deltas:
        raise ValueError(f"no delta in {spec!r}")
    if not name:
        name = os.path.splitext(os.path.basename(deltas[-1]))[0]
    return name, deltas


class Server:
    def __init__(self, base: str, models: list[str], device: str | None = None,
                 dtype=None, base_name: str = "base", quiet: bool = False):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if self.device != "cpu" else torch.float32)
        self.base_ref, self.base_name = base, base_name
        self.base = api.open(base, quiet=quiet)
        self.model, tok = api.load_view(self.base, self.dtype, self.device, quiet)
        if tok is None:
            raise ValueError("the base pack has no tokenizer files, so it can't serve chat")
        self.params = dict(self.model.state_dict(keep_vars=True))
        self.views = {base_name: self.base}
        self.toks = {base_name: (tok, self.model.generation_config)}
        for spec in models:
            name, refs = parse_model(spec)
            if name in self.views:
                raise ValueError(f"model name {name!r} is used twice")
            self.add(name, refs, quiet)
        self.current, self.live = base_name, set()      # live: names that differ from base
        self.lock = threading.Lock()
        self.created = int(time.time())

    def add(self, name: str, refs: list[str], quiet: bool = True):
        v = api.open(self.base_ref, *refs, quiet=quiet)
        for n in changed_names(v):
            if n not in v.tensors:
                raise ValueError(f"{name}: the delta deletes {n}; serve it with its own base "
                                 "pack (`deltapack get ... -o model.mbp`)")
            if n not in self.params:
                raise ValueError(f"{name}: the model has no tensor named {n}")
            if tuple(self.params[n].shape) != tuple(v.tensors[n]["shape"]):
                raise ValueError(f"{name}: the delta changes the shape of {n}; serve it with "
                                 "its own base pack (`deltapack get ... -o model.mbp`)")
        self.views[name] = v
        self.toks[name] = (self._tokenizer(v) if v.files != self.base.files
                           else self.toks[self.base_name])

    def _tokenizer(self, v):
        """Tokenizer and generation settings from a view's own model files."""
        import transformers
        tmp = tempfile.mkdtemp(prefix="deltapack-")
        try:
            for n in v.files:
                with builtins.open(os.path.join(tmp, n), "wb") as f:
                    f.write(v.file_bytes(n))
            tok = transformers.AutoTokenizer.from_pretrained(tmp)
            try:
                gen = transformers.GenerationConfig.from_pretrained(tmp)
            except OSError:
                gen = self.model.generation_config
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return tok, gen

    # ---------------------------------------------------------------- weights

    def activate(self, name: str) -> float:
        """Make the live weights `name`'s; returns seconds spent (0 if already)."""
        if name == self.current:
            return 0.0
        t0 = time.time()
        v = self.views[name]
        want = changed_names(v)
        with self.torch.no_grad():
            for n in sorted(self.live - want):           # back to the base
                self.params[n].copy_(TB.tensor(self.base, n, self.device, self.params[n].dtype))
            for n in sorted(want):
                self.params[n].copy_(TB.tensor(v, n, self.device, self.params[n].dtype))
        self.live, self.current = want, name
        return time.time() - t0

    # ------------------------------------------------------------- generation

    def generate(self, name: str, prompt_ids, max_tokens: int, temperature: float,
                 top_p: float, stop, stream_cb=None):
        """Returns (text, prompt_tokens, completion_tokens, finish_reason)."""
        import transformers
        torch = self.torch
        tok, gen = self.toks[name]
        ids = torch.tensor([prompt_ids], device=self.model.device)
        kw = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                  max_new_tokens=max_tokens, generation_config=gen,
                  pad_token_id=tok.pad_token_id if tok.pad_token_id is not None
                  else tok.eos_token_id)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=0)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        if stop:
            kw.update(stop_strings=stop, tokenizer=tok)
        with self.lock:
            self.activate(name)
            if stream_cb is None:
                with torch.no_grad():
                    out = self.model.generate(**kw)
                new = out[0, ids.shape[1]:].tolist()
            else:
                streamer = transformers.TextIteratorStreamer(tok, skip_prompt=True,
                                                             skip_special_tokens=True)
                res = {}

                def run():
                    try:
                        with torch.no_grad():
                            res["out"] = self.model.generate(**kw, streamer=streamer)
                    except Exception as e:  # noqa: BLE001 - reported to the client
                        res["err"] = e
                        streamer.end()
                t = threading.Thread(target=run, daemon=True)
                t.start()
                for piece in streamer:
                    if piece:
                        stream_cb(piece)
                t.join()
                if "err" in res:
                    raise res["err"]
                new = res["out"][0, ids.shape[1]:].tolist()
        eos = gen.eos_token_id if gen.eos_token_id is not None else tok.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        finish = "stop" if (new and new[-1] in eos) or len(new) < max_tokens else "length"
        text = tok.decode(new, skip_special_tokens=True)
        for s in stop or ():
            if s in text:
                text, finish = text[:text.index(s)], "stop"
        return text, ids.shape[1], len(new), finish

    def chat_ids(self, name: str, messages: list) -> list:
        tok, _ = self.toks[name]
        if not tok.chat_template:
            text = "\n".join(f"{m.get('role')}: {m.get('content')}" for m in messages)
            return tok(text + "\nassistant:")["input_ids"]
        return list(tok.apply_chat_template(messages, add_generation_prompt=True,
                                            tokenize=True, return_dict=True)["input_ids"])


def _content(m: dict) -> dict:
    c = m.get("content")
    if isinstance(c, list):        # [{"type": "text", "text": ...}, ...]
        c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return {"role": m.get("role", "user"), "content": c or ""}


class BadRequest(Exception):
    def __init__(self, msg, status=400, code="invalid_request_error"):
        super().__init__(msg)
        self.status, self.code = status, code


def make_handler(srv: Server, api_key: str | None = None):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            say(f"{self.address_string()} {fmt % args}")

        def _send(self, status, obj):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, e: BadRequest):
            self._send(e.status, {"error": {"message": str(e), "type": e.code,
                                            "param": None, "code": None}})

        def _auth(self):
            if api_key and self.headers.get("Authorization", "") != f"Bearer {api_key}":
                raise BadRequest("invalid API key", 401, "authentication_error")

        def do_GET(self):  # noqa: N802
            try:
                self._auth()
                if self.path.rstrip("/") == "/health":
                    return self._send(200, {"status": "ok", "model": srv.current})
                if self.path.rstrip("/") == "/v1/models":
                    return self._send(200, {"object": "list", "data": [
                        {"id": n, "object": "model", "created": srv.created,
                         "owned_by": "deltapack", "root": v.root}
                        for n, v in srv.views.items()]})
                raise BadRequest(f"no route {self.path}", 404, "not_found")
            except BadRequest as e:
                self._error(e)

        def do_POST(self):  # noqa: N802
            try:
                self._auth()
                path = self.path.rstrip("/")
                if path not in ("/v1/chat/completions", "/v1/completions"):
                    raise BadRequest(f"no route {self.path}", 404, "not_found")
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(n) or b"{}")
                    assert isinstance(req, dict)
                except (ValueError, AssertionError):
                    raise BadRequest("the body must be a JSON object") from None
                self._complete(req, chat=path.endswith("chat/completions"))
            except BadRequest as e:
                self._error(e)
            except Exception as e:  # noqa: BLE001
                self._error(BadRequest(f"{type(e).__name__}: {e}", 500, "server_error"))

        def _complete(self, req, chat):
            name = req.get("model") or next(iter(srv.views))
            if name not in srv.views:
                raise BadRequest(f"unknown model {name!r}; GET /v1/models lists them", 404,
                                 "model_not_found")
            try:
                max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or 256)
                temperature = float(req.get("temperature", 1.0) if req.get("temperature")
                                    is not None else 1.0)
                top_p = float(req.get("top_p") or 1.0)
            except (TypeError, ValueError):
                raise BadRequest("max_tokens, temperature and top_p must be numbers") from None
            if max_tokens < 1:
                raise BadRequest("max_tokens must be at least 1")
            stop = req.get("stop")
            stop = [stop] if isinstance(stop, str) else list(stop or [])
            if chat:
                msgs = req.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    raise BadRequest("messages must be a non-empty list")
                ids = srv.chat_ids(name, [_content(m) for m in msgs])
            else:
                prompt = req.get("prompt")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                if not isinstance(prompt, str):
                    raise BadRequest("prompt must be a string")
                ids = srv.toks[name][0](prompt)["input_ids"]
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            obj = "chat.completion" if chat else "text_completion"
            created = int(time.time())
            if not req.get("stream"):
                text, pt, ct, finish = srv.generate(name, ids, max_tokens, temperature, top_p, stop)
                choice = ({"index": 0, "message": {"role": "assistant", "content": text},
                           "finish_reason": finish} if chat else
                          {"index": 0, "text": text, "finish_reason": finish, "logprobs": None})
                return self._send(200, {"id": rid, "object": obj, "created": created,
                                        "model": name, "choices": [choice],
                                        "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                                                  "total_tokens": pt + ct}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            cobj = "chat.completion.chunk" if chat else "text_completion"

            def event(choice, **extra):
                d = {"id": rid, "object": cobj, "created": created, "model": name,
                     "choices": [dict(index=0, **choice)], **extra}
                self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
                self.wfile.flush()

            def piece(text):
                event({"delta": {"content": text}, "finish_reason": None} if chat else
                      {"text": text, "finish_reason": None, "logprobs": None})
            if chat:
                event({"delta": {"role": "assistant", "content": ""}, "finish_reason": None})
            try:
                _, pt, ct, finish = srv.generate(name, ids, max_tokens, temperature, top_p,
                                                 stop, stream_cb=piece)
            except Exception as e:  # noqa: BLE001 - headers are sent: report in the stream
                self.wfile.write(b"data: " + json.dumps({"error": {
                    "message": f"{type(e).__name__}: {e}", "type": "server_error"}}).encode()
                    + b"\n\n")
            else:
                usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
                event({"delta": {}, "finish_reason": finish} if chat else
                      {"text": "", "finish_reason": finish, "logprobs": None}, usage=usage)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
    return H


def run(base: str, models: list[str], host: str = "127.0.0.1", port: int = 8000,
        device: str | None = None, api_key: str | None = None, quiet: bool = False):
    srv = Server(base, models, device=device, quiet=quiet)
    httpd = ThreadingHTTPServer((host, port), make_handler(srv, api_key))
    names = ", ".join(srv.views)
    say(f"serving {names} at http://{host}:{httpd.server_address[1]}/v1  (Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
