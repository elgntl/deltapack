"""The simple way to use deltapack, from Python or through the CLI.

    import deltapack as dp
    dp.base("Qwen/Qwen2.5-0.5B-Instruct")                     # -> Qwen2.5-0.5B-Instruct.mbp
    dp.make("Qwen2.5-0.5B-Instruct.mbp", "org/my-finetune")    # -> my-finetune.mdp
    dp.get("Qwen2.5-0.5B-Instruct.mbp", "my-finetune.mdp", out="my-finetune/")
    model, tok = dp.load("Qwen2.5-0.5B-Instruct.mbp", "my-finetune.mdp")

Anywhere a model is asked for, a local folder or a Hugging Face name works;
anywhere a pack is asked for, a local file, "org/repo/file.mdp" or "org/repo"
works. Given a delta alone, the base it goes on is found by fingerprint:

    model, tok = dp.load("org/some-delta")      # downloads the delta and its base
"""
from __future__ import annotations

import builtins
import importlib
import json
import os
import shutil
import tempfile

from . import gguf_import as GI
from . import hub
from . import methods as M
from . import pack as P
from . import patches as X
from . import st
from .ui import Steps, file_size, info as say, size


def _name(ref: str) -> str:
    if GI.is_gguf(ref):
        return GI.model_name(ref)
    return os.path.basename(os.path.normpath(ref.split("@")[0])) or "model"


def _ref(ref: str) -> str:
    """What a pack records about where a model came from: a Hub name as given,
    a local path only by its folder name (never the full path)."""
    if GI.is_gguf(ref):
        return ref if hub.GGUF_FILE.match(ref) and not os.path.exists(ref) else os.path.basename(ref)
    return ref if hub.is_repo_id(ref) else _name(ref)


def open(base: str, *deltas: str, quiet: bool = True, strength: float | None = None):
    """A lazy view of base + deltas (nothing is written). `base` may also be a delta:
    the packs under it are found by fingerprint (hub.resolve). strength scales the
    last delta's change (1 = as made, 0.5 = halfway, 0 = off)."""
    paths = hub.resolve([base, *deltas], None if quiet else say)
    v = P.Pack(paths[0])
    for d in paths[1:]:
        v = P.Applied(v, d)
    if strength is not None and float(strength) != 1.0:
        if len(paths) < 2:
            raise ValueError("--strength needs a delta")
        from .combine import Scaled
        v = Scaled(v, strength)
        if v.unscaled:
            say(f"note: {len(v.unscaled)} new or resized tensors (e.g. {v.unscaled[0]}) "
                "are used as they are; strength can't scale them", quiet)
    return v


def base(model: str, out: str | None = None, *, group: int = 32, output_bits: int = 8,
         quiet: bool = False) -> str:
    """Make a 4-bit base pack (.mbp) from a model folder or Hugging Face name.
    output_bits=8 keeps the output layer at 8 bits (more accurate, a little bigger)."""
    with Steps(3, quiet) as go:
        go.step("Getting the model", still=True)
        path = hub.model(model, None if quiet else say)
        out = out or _name(model) + ".mbp"
        P.pack_base(path, out, group, source=_ref(model), progress=go, output_bits=output_bits)
        go.done(f"{out}  {size(file_size(out))}")
    return out


def _parent_weights(parent) -> str | None:
    """The original weights of the model the delta goes on, if known and reachable."""
    ref = parent.meta.get("target_id") or parent.meta.get("source")
    if ref and not GI.is_gguf(ref) and (os.path.exists(ref) or hub.is_repo_id(ref)):
        return ref
    return None


def make(base: str, finetune: str, out: str | None = None, *, on: tuple = (),
         method: str = "auto", base_weights: str | None = None,
         opt: M.Options | None = None, quiet: bool = False,
         target_size=None, max_kl=None, optimize=None, max_error=None, eval_text=None,
         calib=None) -> str:
    """Make a delta pack (.mdp) that turns `base` (plus the deltas in `on`, in
    order) into `finetune`: a model folder, a Hugging Face name, a LoRA adapter, or a
    GGUF file ("file.gguf" or "org/repo/file.gguf"). With the original weights at hand,
    the rounding in a GGUF file is told apart from the fine-tune's changes.

    method "auto" picks per tensor: a small low-rank adapter where the change is
    low-rank, otherwise new 4-bit codes. It needs the original weights of the
    model the delta goes on; they are found from the pack when it was made from
    a Hugging Face name, or given with base_weights=. Without them, "auto"
    falls back to "grid4" (always works, deltas are larger).

    "auto-v2" also tries indexed, sparse, hybrid and independent encodings.
    target_size is a hard byte cap (also accepts MB or MiB). max_error limits
    per-tensor relative RMS error. max_kl measures the assembled causal LM on
    eval_text or built-in prompts. Supplying controls enables auto-v2.

    "auto-v3" runs the fine-tune (it needs PyTorch and transformers) on texts it writes
    itself, measures how much each layer, row and column matters for its answers, and
    spends the bytes there: smaller deltas that are closer to a model that changed a lot.
    It takes target_size and max_kl, too."""
    measured = method in (M.MEASURED, M.V4)
    adaptive = method in M.ADVANCED or any(v is not None for v in (target_size, max_kl, optimize,
                                                                    max_error))
    steps = (9 if measured else 5 if adaptive                  # it checks every tensor at the end
             else 3 if method == "grid4" and base_weights is None else 4)  # nothing to compare with
    steps += max_kl is not None                                # the finished delta is run
    steps += (measured or max_kl is not None) and GI.is_gguf(finetune)     # from a folder
    with Steps(steps, quiet) as go:
        go.step("Getting the models", still=True)
        return _make(go, base, finetune, out, on, method, base_weights, opt, quiet, calib,
                     dict(target_size=target_size, max_kl=max_kl, optimize=optimize,
                          max_error=max_error, eval_text=eval_text))


def _make(go, base, finetune, out, on, method, base_weights, opt, quiet, calib, controls) -> str:
    log = None if quiet else say
    chain = hub.resolve([base, *on], log)
    parent = open(*chain, quiet=True)
    gg = hub.gguf(finetune, log) if GI.is_gguf(finetune) else None
    ft = gg or hub.model(finetune, log)
    out = out or _name(finetune) + ".mdp"
    from . import lora
    max_kl = controls["max_kl"]
    if method == "auto" and any(v is not None for v in controls.values()):
        method = "auto-v2"
    if calib is not None:
        from .tlm import load_hessians
        controls.update(hess=load_hessians(calib), calib_path=calib)
    if not gg and lora.is_adapter(ft):
        if method in (*M.ADVANCED, M.MEASURED, M.V4) or any(v is not None for v in controls.values()):
            raise ValueError("adaptive encoding needs a full checkpoint. Merge the LoRA first")
        with builtins.open(os.path.join(ft, "adapter_config.json")) as f:
            cfg = json.load(f)
        want, have = cfg.get("base_model_name_or_path", ""), P._label(parent)
        if want and _name(want) != _name(have):
            say(f"warning: this adapter was trained on {want}, but the base is {have}", quiet)
        go.steps = 4
        meta = lora.pack_lora(parent, ft, out, target_id=_ref(finetune), parent_id=have,
                              progress=go)
        counts = json.loads(meta.get("kinds", "{}"))
        mix = ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1]))
        go.done(f"{out}  {size(file_size(out))}, {mix}")
        return out
    # Whole and indexed codes don't need the original weights: don't download them.
    infer = (gg or method not in ("full", *X.INDEXED)
             or parent.meta.get("source_weights_sha256"))
    found = _parent_weights(parent) if infer and not base_weights else None
    bw = base_weights or found
    if method in ("auto", "lowrank", "sign1", "sparse", "lowrank+sparse") and not bw:
        if method != "auto":
            raise ValueError(f"method {method} needs the original weights of the model the "
                             "delta goes on: pass base_weights= (--base-weights)")
        say("note: original base weights not found, so using grid4 (pass --base-weights "
            "for smaller deltas)", quiet)
        method = "grid4"
    elif method in ("auto-v2", M.MEASURED, M.V4) and not bw:
        say("note: original base weights not found, so small changes may be rounded away "
            "(pass --base-weights for smaller, closer deltas)", quiet)
    if gg and not bw:
        say("note: without the original base weights the rounding in a GGUF file can't be told "
            "from the fine-tune's changes, so this delta is much larger (pass --base-weights)",
            quiet)
    bw_path = hub.model(bw, log) if bw and (gg or method != "grid4") else None
    tmp = None

    def model(weights):
        """The fine-tune as pack_delta takes it."""
        nonlocal tmp
        if not gg:
            return ft
        m = GI.on_pack(gg, parent, weights, opt, log)
        if max_kl is None and method not in (M.MEASURED, M.V4):
            return m
        from .hfout import export_folder             # it is run, so it has to be a folder
        tmp = tmp or tempfile.mkdtemp(prefix=".deltapack-", dir=os.path.dirname(os.path.abspath(out)))
        path = os.path.join(tmp, "model")
        shutil.rmtree(path, ignore_errors=True)
        export_folder(m, path, progress=go)
        return path

    if go.steps > 3 and not (bw_path and parent.meta.get("source_weights_sha256")):
        go.skip()                                    # no original weights to check
    try:
        return _encode(go, parent, model, out, finetune, method, bw_path, found, opt, quiet,
                       controls, chain[0])
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def _encode(go, parent, model, out, finetune, method, bw_path, found, opt, quiet, controls, base):
    ft = model(bw_path)
    try:
        meta = P.pack_delta(parent, ft, out, target_id=_ref(finetune), parent_id=P._label(parent),
                            method=method, base_weights=bw_path, opt=opt, progress=go, **controls)
    except P.SourceMismatch:
        if not (found and method in ("auto", "auto-v2", M.MEASURED, M.V4)):
            raise
        # Found by name, not given: the model there changed since the base pack was
        # made (a new upload, a replaced folder). grid4 needs no original weights.
        fallback = "grid4" if method == "auto" else method
        say(f"note: {found} has changed since the pack this delta goes on was made, so "
            f"using {fallback} without source weights (pass the original weights with "
            "--base-weights for smaller deltas)",
            quiet)
        ft = model(None)
        meta = P.pack_delta(parent, ft, out, target_id=_ref(finetune),
                            parent_id=P._label(parent), method=fallback, opt=opt, progress=go, **controls)
    counts = json.loads(meta.get("kinds", "{}"))
    mix = ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1]))
    go.done(f"{out}  {size(file_size(out))}" + (f", {mix}" if mix else ""))
    base_bytes = file_size(base)
    if file_size(out) > 0.75 * base_bytes:
        say(f"note: this delta is {file_size(out) / base_bytes:.0%} of the base pack's size. "
            "The model changed almost everywhere (a retrain?); a new base pack "
            "(`deltapack base`) is about as big and a little more accurate.", quiet)
    return out


def from_gguf(gguf: str, out: str | None = None, *, base: str | None = None,
              quiet: bool = False) -> str:
    """Turn a GGUF file ("file.gguf" or "org/repo/file.gguf") into a normal safetensors
    model folder.

    base: the model it was fine-tuned from (folder or Hugging Face name). Its settings
    and tokenizer are used, and its weights tell the rounding in the file apart from the
    fine-tune's changes. Without it, everything comes from the file, as it is there."""
    from .hfout import export_folder
    log = None if quiet else say
    out = out or _name(gguf)
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        raise ValueError(f"{out} already exists and is not empty; choose a new folder")
    with Steps(3, quiet) as go:
        go.step("Getting the model", still=True)
        path = hub.gguf(gguf, log)
        weights = hub.model(base, log) if base else None
        go.step("Reading the settings and tokenizer")
        m = GI.on_model(path, weights, log) if base else GI.alone(path, log)
        export_folder(m, out, progress=go)
        go.done(f"{out}  {size(file_size(out))}")
    if not base:
        for n in GI.notes(m.r):
            say(n, quiet)
    return out


def get(base: str, *deltas: str, out: str, dtype: str = "auto", quiet: bool = False,
        strength: float | None = None) -> str:
    """Apply deltas to a base pack and write the result: a Hugging Face model
    folder (default), or a 4-bit .mbp when `out` ends in .mbp."""
    if out.endswith(".mbp") and strength is not None and float(strength) != 1.0:
        raise ValueError("a .mbp can't hold a strength; make a delta at that strength with "
                         "`deltapack merge ... --strength`, or write a folder")
    with Steps(3 if out.endswith(".mbp") else 2, quiet) as go:
        go.step("Getting the packs", still=True)
        v = open(base, *deltas, quiet=quiet, strength=strength)
        if out.endswith(".mbp"):
            P.write_view(v, out, progress=go)
        else:
            from .hfout import export_folder
            export_folder(v, out, dtype=dtype, progress=go)
        go.done(f"{out}  {size(file_size(out))}")
    return out


def gguf(base: str, *deltas: str, out: str, lora: bool = False, adapter_only: bool = False,
         llama_cpp: str | None = None, quiet: bool = False, strength: float | None = None,
         merge_type: str = "q8_0", hints: bool = True) -> dict:
    """Write base + deltas as one GGUF file (Q4_0) for llama.cpp, Ollama and other
    GGUF runners, plus an Ollama Modelfile. The base's 4-bit codes are copied
    exactly; tensors a delta adds layers to are merged and stored as 8-bit (Q8_0).
    lora=True keeps low-rank layers exact in `<out>.lora.gguf` for llama.cpp's
    --lora instead; adapter_only writes just that adapter."""
    from . import gguf_export as G
    if not out.endswith(".gguf"):
        out += ".gguf"
    with Steps(4, quiet) as go:
        go.step("Getting the packs", still=True)
        v = open(base, *deltas, quiet=quiet, strength=strength)
        if adapter_only and G.changed_files(v):
            say("note: the delta also changes " + ", ".join(G.changed_files(v)) + "; an adapter "
                "can't carry files, so the base's are used", quiet)
        r = G.export(v, out, lora=lora, adapter_only=adapter_only, llama_cpp=llama_cpp,
                     progress=go, log=None if quiet else say, merge_type=merge_type)
        go.done(", ".join(f"{p}  {size(file_size(p))}" for p in (r["main"], r["adapter"]) if p))
    if r["merged"]:
        bits = "6- or 8-bit" if merge_type == "q6_k" else "8-bit"
        say(f"{len(r['merged'])} tensors changed by the deltas were merged and stored as {bits} "
            "(use --lora for a 4-bit file plus an exact adapter for llama.cpp)" if not lora else
            f"note: {len(r['merged'])} tensors were merged and stored as {bits} (an adapter "
            "can't hold them)", quiet)
    if r["main"] and not r["adapter"]:
        mf = out[: -len(".gguf")] + ".Modelfile"
        with builtins.open(mf, "w") as f:
            f.write(G.modelfile(r["main"]))
        r["modelfile"] = mf
        say(f"llama.cpp: llama-cli -m {out}", quiet or not hints)
        say(f"Ollama:    ollama create NAME -f {mf}  (or: deltapack ollama ...)", quiet or not hints)
    elif r["adapter"]:
        m = r["main"] or "BASE.gguf"
        say(f"llama.cpp: llama-cli -m {m} --lora {r['adapter']}", quiet)
        say("(Ollama no longer loads LoRA adapters: export without --lora for Ollama)", quiet)
    return r


def ollama(base: str, *deltas: str, name: str | None = None, strength: float | None = None,
           merge_type: str = "q8_0", keep: str | None = None, llama_cpp: str | None = None,
           quiet: bool = False) -> str:
    """Put base + deltas into Ollama as one model; returns its name (`ollama run NAME`).
    Exports a GGUF file (as gguf() does), runs `ollama create`, and deletes the file,
    since Ollama keeps its own copy (keep=DIR keeps it there). The default name comes
    from the fine-tune, e.g. 'qwen2.5-0.5b-instruct-abliterated-v3'."""
    from . import to_ollama as O
    exe = O.binary()
    O.check_running(exe)
    v = open(base, *deltas, quiet=quiet, strength=strength)
    name = O.check_name(name or O.default_name(v, strength))
    folder = keep or tempfile.mkdtemp(prefix="deltapack-ollama-")
    os.makedirs(folder, exist_ok=True)
    try:
        out = os.path.join(folder, name.replace(":", "-").replace("/", "-") + ".gguf")
        r = gguf(base, *deltas, out=out, strength=strength, merge_type=merge_type,
                 llama_cpp=llama_cpp, quiet=quiet, hints=False)
        say(f"adding {name} to Ollama (this takes a moment)", quiet)
        O.create(exe, name, folder, r["modelfile"], quiet)
    finally:
        if not keep:
            shutil.rmtree(folder, ignore_errors=True)
    say(f"ready: ollama run {name}", quiet)
    return name


def merge(base: str, *deltas: str, out: str, on: tuple = (), strength=None,
          quiet: bool = False) -> str:
    """Merge deltas made for the same parent (base + `on`) into one delta.
    strength: None (every delta at 1), or one number per delta."""
    from . import combine as MG
    with Steps(4, quiet) as go:
        go.step("Getting the packs", still=True)
        parent = open(base, *on, quiet=quiet)
        paths = [hub.fetch(d, None if quiet else say)[0] for d in deltas]
        if strength is not None and not isinstance(strength, (list, tuple)):
            strength = [strength] * len(paths)
        r = MG.merge(parent, paths, out, strengths=strength, parent_id=P._label(parent),
                     progress=go)
        counts = json.loads(r["meta"]["kinds"])
        mix = ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1]))
        go.done(f"{out}  {size(file_size(out))}, {mix}")
    if r["file_notes"]:
        say("note: more than one delta changes " + ", ".join(r["file_notes"]) +
            "; the last one's version is used", quiet)
    if r["lost"]:
        say(f"note: in {len(r['lost'])} tensors (e.g. {r['lost'][0]}) most of a delta's change "
            "can't be stored in 4-bit codes and was lost. Low-rank and sparse deltas merge "
            "exactly; for others, merge the full models and make one delta from the result", quiet)
    return out


def push(pack_path: str, repo: str | None = None, *, private: bool = False,
         quiet: bool = False) -> str:
    """Upload a pack to a Hugging Face repo (default '<you>/<pack name>-deltapack')
    and list it on the repo's card, tagged so its deltas and bases can be found.
    Returns 'repo/file'."""
    from . import hub
    with Steps(3, quiet) as go:
        ref = hub.push(pack_path, repo, private=private, log=None if quiet else say, go=go)
        repo = ref.rsplit("/", 1)[0]
        go.done(f"pushed: https://huggingface.co/{repo}   (try it: deltapack chat {repo})")
    return ref


def search(ref: str | None = None, *, limit: int = 50) -> list[dict]:
    """Packs on Hugging Face: the deltas that go on `ref` (a pack file, a Hub pack
    'org/repo/file' or a root), or with no ref every deltapack repo's packs.
    Finds packs uploaded with `push` from deltapack 0.4 on."""
    return hub.search(ref, limit=limit)


def pull(ref: str, *, quiet: bool = False) -> list[str]:
    """Download a pack ('org/repo' or 'org/repo/file.mdp') and the base (and deltas)
    it goes on, found by their fingerprints. Returns local paths, base first. (open,
    get, load and chat do this by themselves.)"""
    from . import hub
    with Steps(2, quiet) as go:
        go.step("Downloading", still=True)
        paths = hub.pull(ref, log=None if quiet else say)
        go.step("Checking that they fit together")
        open(*paths, quiet=True)
        go.done()
    return paths


def info(path: str) -> dict:
    """What a pack holds, without reading its tensors."""
    f = st.SafeFile(hub.fetch(path)[0])
    m = f.metadata
    tensors = json.loads(m.get("tensors", "{}"))
    kinds = {}
    for t in tensors.values():
        k = t["kind"]
        if k == "q4g+stack":
            k = f"stack of {len(t['layers'])}"
        kinds[k] = kinds.get(k, 0) + 1
    files = json.loads(m.get("files", "{}"))
    r = {"path": path, "bytes": os.path.getsize(f.path), "format": m.get("format"),
         "tensors": len(tensors), "kinds": kinds, "signed": "signature" in m}
    if m.get("format") == P.MBP:
        r.update(kind="base pack", model=m.get("source", ""), root=m["root_sha256"],
                 source_dtype=m.get("source_dtype"), files=sorted(files),
                 calibrated="calibration" in m, group=int(m.get("group_size", 0)),
                 scale_rule=m.get("scale_rule"))
    else:
        r.update(kind="delta pack", model=m.get("target_id", ""), goes_on=m.get("parent_id", ""),
                 method=m.get("method"), needs_root=m.get("base_root_sha256"),
                 root=m.get("root_sha256_out"),
                 files={k: v["kind"] for k, v in files.items()})
        if "encoder" in m:
            r.update(encoder=m["encoder"], optimize=m["optimize"], options=json.loads(m["options"]))
            for k in ("target_bytes", "max_error", "kl", "max_kl", "eval_tokens"):
                if k in m:
                    r[k] = int(m[k]) if k in ("target_bytes", "eval_tokens") else float(m[k])
    return r


def packs(folder: str = ".") -> list[dict]:
    """Packs on this computer: those in `folder`, then those downloaded from the Hub
    (each with `ref`, its Hub name). Every entry is info() plus `where`."""
    out = []
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        names = []
    for f in names:
        p = os.path.join(folder, f)
        if f.endswith(hub.PACK_EXT) and os.path.isfile(p):
            try:
                out.append(dict(info(p), where="here", ref=p))
            except Exception:
                continue
    for ref, p in hub.cached_packs():
        try:
            out.append(dict(info(p), where="downloaded", ref=ref, path=p))
        except Exception:
            continue
    return out


def load(base: str, *deltas: str, dtype=None, device: str | None = None, quiet: bool = True,
         strength: float | None = None):
    """Load base + deltas as a transformers model and tokenizer.

    device defaults to "cuda" when PyTorch sees a GPU, else "cpu"; dtype defaults to
    float16 on GPU and float32 on CPU. Weights are built in memory on the device:
    nothing is written to disk."""
    with Steps(4, quiet) as go:
        go.step("Getting the packs", still=True)
        v = open(base, *deltas, quiet=quiet, strength=strength)
        go.step("Starting PyTorch")
        try:
            import torch
            importlib.import_module("transformers")
        except ImportError:
            raise ValueError("load, chat and serve need PyTorch and transformers: "
                             "pip install 'deltapack[torch]'  (`deltapack doctor` checks your "
                             "setup)") from None
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = dtype or (torch.float16 if device != "cpu" else torch.float32)
        model = load_view(v, dtype, device, quiet, go)
        go.done("model loaded")
    return model


def own_settings(folder: str, default):
    """The model's own generation_config.json, or `default`. Some models name the token that ends
    an answer only there."""
    import transformers
    try:
        return transformers.GenerationConfig.from_pretrained(folder)
    except (OSError, TypeError):               # no such file, or not a readable one
        return default


def no_length_limit(gen):
    """The same settings without a length of their own, for chat and serve: they always set one, and
    transformers prints a note about two limits otherwise."""
    gen.max_length = type(gen)().max_length
    return gen


def load_view(v, dtype, device: str, quiet: bool = True, go=None):
    """load() for a pack view; dtype is a torch dtype. go: the ui.Steps to go on with."""
    if go is None:
        with Steps(3, quiet) as go:
            go.step("Starting PyTorch")
            model = load_view(v, dtype, device, quiet, go)
            go.done()
            return model
    import transformers
    if "config.json" not in getattr(v, "files", {}):
        raise ValueError("this pack has no config.json (packs made before deltapack 0.2 "
                         "don't carry model files); remake it with `deltapack base`")
    from . import torch_backend as TB
    tmp = tempfile.mkdtemp(prefix="deltapack-")
    try:
        for n in v.files:                      # config and tokenizer only: small
            with builtins.open(os.path.join(tmp, n), "wb") as f:
                f.write(v.file_bytes(n))
        transformers.utils.logging.disable_progress_bar()
        cfg = transformers.AutoConfig.from_pretrained(tmp)
        sd = TB.state_dict(v, device, dtype, progress=go)
        go.step("Starting the model")
        arch = (cfg.architectures or [""])[0]
        cls = getattr(transformers, arch, None)
        if cls is None:
            auto = (transformers.AutoModelForCausalLM if arch.endswith("ForCausalLM")
                    else transformers.AutoModel)
            cls = auto._model_mapping[type(cfg)]
        try:
            model = cls.from_pretrained(None, config=cfg, state_dict=sd, dtype=dtype,
                                        device_map={"": device})
        except (ImportError, ValueError, TypeError):  # no device_map support here
            model = cls.from_pretrained(None, config=cfg, state_dict=sd, dtype=dtype).to(device)
        del sd
        model.eval()
        if getattr(model, "generation_config", None) is not None:
            model.generation_config = own_settings(tmp, model.generation_config)
        tok = None
        if any(n.startswith("tokenizer") for n in v.files):
            tok = transformers.AutoTokenizer.from_pretrained(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return model, tok
