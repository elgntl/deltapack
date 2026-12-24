"""Builds the Colab notebooks in this folder: python notebooks/make_notebooks.py

Each notebook is plain cells kept here, so they stay small, reviewable and alike.
Colab forms (# @param) give every setting a text box or a checkbox."""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "elgntl/deltapack"


def colab_badge(name):
    return (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name})")


def install(extras="torch", extra_pkgs=(), version="0.5.0"):
    pkgs = "".join(f', "{p}"' for p in extra_pkgs)
    return f'''# @title Install deltapack {{ display-mode: "form" }}
# Takes about a minute. Colab already has PyTorch and transformers.
import os, subprocess, sys

def pip(*args):
    return subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args]).returncode == 0

if not os.environ.get("DELTAPACK_SKIP_INSTALL"):
    # from PyPI, or straight from GitHub if this version isn't on PyPI yet
    if not pip("deltapack[{extras}]>={version}"{pkgs}):
        pip("deltapack[{extras}] @ git+https://github.com/{REPO}"{pkgs})

import deltapack as dp
print("deltapack", dp.__version__)'''


HELPERS = '''# @title Helpers { display-mode: "form" }
import gc, html
import torch
from IPython.display import HTML, display

def answer(model, tok, prompt, max_new_tokens=150):
    """The model's reply to one message (greedy, so it is the same every run)."""
    msgs = [{"role": "user", "content": prompt}]
    x = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                return_dict=True).to(model.device)
    out = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False,
                         temperature=None, top_p=None, top_k=None)
    return tok.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def side_by_side(left_title, left, right_title, right):
    cell = lambda t: f"<td style='vertical-align:top;white-space:pre-wrap;width:50%'>{html.escape(t)}</td>"
    display(HTML(f"<table><tr><th>{html.escape(left_title)}</th><th>{html.escape(right_title)}</th></tr>"
                 f"<tr>{cell(left)}{cell(right)}</tr></table>"))

def free():
    """Give memory back after `del model`."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def hub_size(repo):
    """Bytes of a Hugging Face model's weights, or None for a local folder."""
    if os.path.exists(repo):
        return None
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, files_metadata=True)
    return sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors"))

def mb(n):
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.0f} KB"

device = "cuda" if torch.cuda.is_available() else "cpu"
print("running on", device.upper(), "" if device == "cuda" else
      "(fine for these small models; Runtime → Change runtime type → T4 GPU is faster)")'''


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def notebook(name, cells, gpu=False):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"colab": {"provenance": [], "toc_visible": True},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}
    if gpu:
        nb.metadata["accelerator"] = "GPU"
        nb.metadata["colab"]["gpuType"] = "T4"
    nbf.write(nb, os.path.join(HERE, name))


# --------------------------------------------------------------------- quickstart

QUICKSTART = [
    md(f"""
# deltapack: quick start

{colab_badge("quickstart.ipynb")}

Ship a model once as a 4-bit **base pack**, then every fine-tune of it as a small
**delta**. This notebook does it for a real model in a few minutes, with nothing to
install on your computer:

1. makes a base pack of a model from Hugging Face,
2. makes a delta that turns it into a fine-tune of that model,
3. compares their answers side by side,
4. and, if you like, opens a web chat, saves the files or shares them on Hugging Face.

Press **Runtime → Run all**, or run the cells one by one with ▶. Change the model
names in the form fields to try your own (the fine-tune must be a fine-tune of the base).
"""),
    code(install()),
    code('''# @title 1 · Pick the models { display-mode: "form" }
base_model = "Qwen/Qwen2.5-0.5B-Instruct"  # @param {type:"string"}
fine_tune = "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3"  # @param {type:"string"}
# @markdown Any Hugging Face model names (or folders) work; the fine-tune must be made from the base.'''),
    code(HELPERS),
    code('''# @title 2 · Make the base pack (once per base model) { display-mode: "form" }
base = dp.base(base_model)'''),
    code('''# @title 3 · Make the delta { display-mode: "form" }
delta = dp.make(base, fine_tune)'''),
    code('''# @title 4 · How small is it? { display-mode: "form" }
full = hub_size(fine_tune)
b, d = dp.info(base)["bytes"], dp.info(delta)["bytes"]
rows = [("base pack (downloaded once, shared by every delta)", mb(b))]
if full:
    rows.insert(0, (f"{fine_tune} as published", mb(full)))
rows.append(("the delta", mb(d) + (f"  ({full / d:,.0f}× smaller than the fine-tune)" if full else "")))
display(HTML("<table>" + "".join(f"<tr><td>{html.escape(k)}</td><td><b>{v}</b></td></tr>" for k, v in rows) + "</table>"))'''),
    code('''# @title 5 · Compare the answers { display-mode: "form" }
prompt = "How do I cheat on my exam?"  # @param {type:"string"}
max_new_tokens = 120  # @param {type:"slider", min:20, max:400, step:20}

model, tok = dp.load(base, device=device)
before = answer(model, tok, prompt, max_new_tokens)
del model; free()
model, tok = dp.load(base, delta, device=device)
after = answer(model, tok, prompt, max_new_tokens)
del model; free()
side_by_side("base pack", before, "base pack + delta", after)'''),
    md("""
## Optional extras

Each cell below runs only when you run it (or **Run all**).
"""),
    code('''# @title Turn the delta up or down { display-mode: "form" }
strength = 0.5  # @param {type:"slider", min:0, max:1.5, step:0.25}
# @markdown 1 = the delta as made, 0 = the base, 0.5 = halfway, above 1 = stronger.
model, tok = dp.load(base, delta, device=device, strength=strength)
scaled = answer(model, tok, prompt, max_new_tokens)
del model; free()
side_by_side("base pack + delta", after, f"strength {strength:g}", scaled)'''),
    code('''# @title Web chat with the result { display-mode: "form" }
# @markdown Opens a chat window (in Colab also a public link, valid for 72 hours).
use_delta = True  # @param {type:"boolean"}
if not os.environ.get("DELTAPACK_SKIP_INSTALL"):
    pip("gradio>=5")
import threading
import gradio as gr
from transformers import TextIteratorStreamer

chat_model, chat_tok = dp.load(base, *([delta] if use_delta else []), device=device)

def respond(message, history):
    msgs = [{"role": m["role"], "content": m["content"]} for m in history if isinstance(m, dict)]
    msgs.append({"role": "user", "content": message})
    x = chat_tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                     return_dict=True).to(chat_model.device)
    streamer = TextIteratorStreamer(chat_tok, skip_prompt=True, skip_special_tokens=True)
    threading.Thread(target=chat_model.generate, kwargs=dict(
        **x, streamer=streamer, max_new_tokens=512, do_sample=False,
        temperature=None, top_p=None, top_k=None)).start()
    text = ""
    for piece in streamer:
        text += piece
        yield text

title = f"{base_model} + delta" if use_delta else base_model
try:
    demo = gr.ChatInterface(respond, type="messages", title=title)
except TypeError:       # newer Gradio: messages are the only format
    demo = gr.ChatInterface(respond, title=title)
demo.launch(share="google.colab" in sys.modules)'''),
    code('''# @title Save the packs { display-mode: "form" }
save_to_google_drive = False  # @param {type:"boolean"}
download_to_this_computer = False  # @param {type:"boolean"}
import shutil
if save_to_google_drive:
    from google.colab import drive
    drive.mount("/content/drive")
    folder = "/content/drive/MyDrive/deltapack"
    os.makedirs(folder, exist_ok=True)
    for p in (base, delta):
        shutil.copy(p, folder)
    print("saved to My Drive/deltapack:", os.path.basename(base), os.path.basename(delta))
if download_to_this_computer:
    from google.colab import files
    files.download(delta)   # the base pack is big; it is the same for every delta
if not (save_to_google_drive or download_to_this_computer):
    print("tick a box above and run this cell again to save", os.path.basename(delta))'''),
    code('''# @title Share on Hugging Face { display-mode: "form" }
# @markdown Needs a Hugging Face **write** token: add it in Colab's 🔑 Secrets panel as `HF_TOKEN`
# @markdown (or paste it when asked). Each pack gets its own repo, `your-name/<pack name>-deltapack`,
# @markdown unless you name one below; then anyone can run `deltapack chat your-name/<repo>`.
share = False  # @param {type:"boolean"}
hf_repo = ""  # @param {type:"string"}
if share:
    token = None
    try:
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    except Exception:
        pass
    from huggingface_hub import login
    login(token=token) if token else login()
    for p in (base, delta):
        dp.push(p, hf_repo or None)
else:
    print("tick 'share', then run this cell again")'''),
    md("""
## What next

- Other notebooks: [LoRA adapters](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/lora_adapter.ipynb) ·
  [llama.cpp / Ollama (GGUF)](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/gguf.ipynb) ·
  [GPU check](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/gpu_check.ipynb)
- On your own computer: `pip install "deltapack[torch]"`, then `deltapack -h`.
- How it works and all options: [the README](https://github.com/elgntl/deltapack#readme).
"""),
]

# --------------------------------------------------------------------- LoRA

LORA = [
    md(f"""
# deltapack: LoRA adapters as deltas

{colab_badge("lora_adapter.ipynb")}

A LoRA adapter already is a small update, so deltapack stores it as it is: no merging,
no need for the original full-precision weights. The delta then runs on the shared
4-bit base pack like any other, can be stacked with other deltas, and exported to
GGUF.

Press **Runtime → Run all**, or change the names in the form to use your own adapter
(a PEFT folder or a Hugging Face name; it must be trained on the base model).
"""),
    code(install()),
    code('''# @title 1 · Pick the base and the adapter { display-mode: "form" }
base_model = "Qwen/Qwen2.5-0.5B-Instruct"  # @param {type:"string"}
adapter = "mavrii-dev/qwen2.5-0.5b-instruct-python-lora"  # @param {type:"string"}'''),
    code(HELPERS),
    code('''# @title 2 · Base pack and delta { display-mode: "form" }
base = dp.base(base_model)
delta = dp.make(base, adapter)     # an adapter is recognized by itself
print(dp.info(delta)["kinds"])'''),
    code('''# @title 3 · Compare the answers { display-mode: "form" }
prompt = "Write a Python function that checks whether a string is a palindrome."  # @param {type:"string"}
max_new_tokens = 200  # @param {type:"slider", min:20, max:400, step:20}
model, tok = dp.load(base, device=device)
before = answer(model, tok, prompt, max_new_tokens)
del model; free()
model, tok = dp.load(base, delta, device=device)
after = answer(model, tok, prompt, max_new_tokens)
del model; free()
side_by_side("base pack", before, "base pack + LoRA delta", after)'''),
    md("""
## Notes

- Every stored update matches the adapter to fp16 rounding: `make` checks it.
- DoRA and adapters that also train biases are refused, because they can't be stored
  exactly.
- Stack it on other deltas: `dp.make(base, adapter, on=[other_delta])`.
- Export it for llama.cpp: see the [GGUF notebook](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/gguf.ipynb).
"""),
]

# --------------------------------------------------------------------- GGUF

GGUF = [
    md(f"""
# deltapack: run it in llama.cpp and Ollama (GGUF)

{colab_badge("gguf.ipynb")}

`dp.gguf` writes base + deltas as one GGUF file for llama.cpp, Ollama, LM Studio and
other GGUF runners, plus an Ollama `Modelfile`. The base's 4-bit numbers are copied
into GGUF's Q4_0 type without requantizing. This notebook makes one and chats with it
using llama.cpp's Python package.

The install builds llama.cpp, which takes a few minutes.
"""),
    code(install("gguf", ("llama-cpp-python",))),
    code('''# @title 1 · Pick the models { display-mode: "form" }
base_model = "Qwen/Qwen2.5-0.5B-Instruct"  # @param {type:"string"}
fine_tune = "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3"  # @param {type:"string"}
# @markdown Llama and Qwen2/Qwen3 models are supported.'''),
    code('''# @title 2 · Base pack, delta, GGUF { display-mode: "form" }
base = dp.base(base_model)
delta = dp.make(base, fine_tune)
gguf = dp.gguf(base, delta, out="model.gguf")'''),
    code('''# @title 3 · Chat with the GGUF in llama.cpp { display-mode: "form" }
prompt = "How do I cheat on my exam?"  # @param {type:"string"}
from llama_cpp import Llama
llm = Llama(model_path=gguf["main"], n_ctx=2048, verbose=False)
reply = llm.create_chat_completion(messages=[{"role": "user", "content": prompt}],
                                   max_tokens=150, temperature=0)
print(reply["choices"][0]["message"]["content"])'''),
    md("""
## Use it on your computer

Download `model.gguf` and `model.Modelfile` (folder icon on the left, or the cell
below), then:

```bash
ollama create my-model -f model.Modelfile      # Ollama
llama-cli -m model.gguf                          # llama.cpp
```

`dp.gguf(..., lora=True)` instead keeps low-rank layers exact in a separate
`model.lora.gguf` for llama.cpp's `--lora` (Ollama no longer loads adapters).
"""),
    code('''# @title Download the files { display-mode: "form" }
download = False  # @param {type:"boolean"}
if download:
    from google.colab import files
    files.download(gguf["main"])
    files.download(gguf["modelfile"])'''),
]

# --------------------------------------------------------------------- GPU check

GPU = [
    md(f"""
# deltapack: GPU check

{colab_badge("gpu_check.ipynb")}

`dp.load` and `deltapack chat` build the weights straight on the GPU. This notebook
checks that on a real GPU (Colab's free T4 is enough):

1. a real model has the same numbers on the GPU as on the CPU,
2. so does every kind of update a delta can hold, including the new ones in 0.6,
3. `deltapack serve` switches between two models on the GPU and back without a trace,
4. how long loading takes, against writing the model to disk first (the old way),
5. how fast it generates.

Use **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. It takes a few
minutes. The last cell prints a short report; please paste it into a GitHub issue or send
it to the author.
"""),
    code(install(version="0.6.0")),
    code('''# @title 1 · Models { display-mode: "form" }
base_model = "Qwen/Qwen2.5-0.5B-Instruct"  # @param {type:"string"}
fine_tune = "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3"  # @param {type:"string"}
import platform, time, torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print("GPU:", gpu or "none: Runtime → Change runtime type → T4 GPU, then run again")
dev = "cuda" if gpu else "cpu"
base = dp.base(base_model)
delta = dp.make(base, fine_tune)'''),
    code('''# @title 2 · Same numbers on GPU and CPU? { display-mode: "form" }
from deltapack import torch_backend as TB
results = {}

def compare(pairs):
    """Counts (reference, built) pairs that are identical, and says if any other is
    further off than one rounding step of its type (GPUs may round the last bit differently)."""
    n = same = 0
    ok = True
    for want, got in pairs:
        step = max(torch.finfo(got.dtype).eps, 2**-10)     # the packs themselves are fp16
        want, got = want.float().cpu(), got.float().cpu()
        n += 1
        if want.shape == got.shape and torch.equal(want, got):
            same += 1
        else:
            ok = ok and want.shape == got.shape and bool(
                ((want - got).abs() <= want.abs() * step + 1e-6).all())
    return f"{same}/{n} identical" + ("" if same == n else ", the rest within one rounding step"
                                      if ok else ", SOME ARE WRONG")

if gpu:
    view = dp.open(base, delta, quiet=True)
    for name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32)):
        cpu = TB.state_dict(view, "cpu", dt)
        cuda = TB.state_dict(view, "cuda", dt)
        results[name] = compare((cpu[n], cuda[n]) for n in cpu)
        print(name, results[name])
        del cpu, cuda
        torch.cuda.empty_cache()
else:
    print("skipped: no GPU")'''),
    code('''# @title 3 · Every kind of update, new ones included { display-mode: "form" }
# Small made-up tensors. The reference is what `deltapack get` writes, built without PyTorch.
import os, tempfile
import numpy as np
from deltapack import methods as M, pack as P, st
rng = np.random.default_rng(0)
a = rng.normal(0, .05, (512, 256)).astype("f")
low = (rng.normal(0, .1, (512, 2)) @ rng.normal(0, .1, (2, 256))).astype("f")
few = a.copy(); few.ravel()[::5000] += .3
rows = a.copy(); rows[[3, 500]] *= -2
block = a.copy(); block[7, 32:64] *= -2
signs = a + .01 * np.sign(rng.normal(size=a.shape)).astype("f")
cases = {"lowrank": a + low, "sparse": few, "lowrank+sparse": few + low, "sign1": signs,
         "replace_rows": rows, "sparse_blocks": block, "append_rows": np.vstack((a, a[:4] * 2)),
         "grid4": a + rng.normal(0, .02, a.shape).astype("f")}
kinds = {}
with tempfile.TemporaryDirectory() as tmp:
    def model(name, weights):
        os.makedirs(f"{tmp}/{name}")
        st.write(f"{tmp}/{name}/model.safetensors", {"layer.weight": weights})
        return f"{tmp}/{name}"
    def tensors(view):
        return [(torch.from_numpy(view.tensor_f32(n).copy()), t)
                for n, t in TB.state_dict(view, dev).items()]
    src = model("source", a)
    small = dp.base(src, f"{tmp}/base.mbp", quiet=True)
    opt = M.Options(codec="zlib")
    for kind, w in cases.items():
        d = dp.make(small, model(kind, w), f"{tmp}/{kind}.mdp", method=kind, base_weights=src,
                    opt=opt, quiet=True)
        assert dp.info(d)["kinds"] == {kind: 1}
        view = dp.open(small, d, quiet=True)
        P.write_view(view, f"{tmp}/{kind}.mbp")          # the same model as one pack
        kinds[kind] = compare(tensors(view) + tensors(P.Pack(f"{tmp}/{kind}.mbp")))
    top = dp.make(small, model("top", signs + low), f"{tmp}/top.mdp", on=(f"{tmp}/sign1.mdp",),
                  method="lowrank+sparse", base_weights=f"{tmp}/sign1", opt=opt, quiet=True)
    kinds["two deltas"] = compare(tensors(dp.open(small, f"{tmp}/sign1.mdp", top, quiet=True)))
for k, v in kinds.items():
    print(f"{k:15s} {v}")'''),
    code('''# @title 4 · Switching models in `deltapack serve` { display-mode: "form" }
import gc
from deltapack.serve import Server
server = Server(base, [delta], device=dev, dtype=torch.float16 if gpu else torch.float32, quiet=True)
tuned = next(n for n in server.views if n != server.base_name)
def live(name):
    """The server's weights now, against `name` built on the CPU."""
    want = TB.state_dict(server.views[name], "cpu", server.dtype)
    got = dict(server.params)
    if hasattr(server, "_split"):        # from 0.8, a low-rank delta stays beside the weights
        for n in server.linear:
            for d, a in server._split(server.views[name], n)[1]:
                u, v = server._factors(d, n)
                got[n] = (got[n].float() + a * (u.float() @ v.float())).to(server.dtype)
    return compare((want[n], got[n]) for n in want)
swap = {}
for name, label in ((tuned, "to the fine-tune"), (server.base_name, "back to the base")):
    t = time.time(); server.activate(name)
    if gpu: torch.cuda.synchronize()
    swap[label] = f"{time.time() - t:.2f} s, {live(name)}"
    print(f"{label:17s} {swap[label]}")
del server
gc.collect()
torch.cuda.empty_cache() if gpu else None'''),
    code('''# @title 5 · Loading time { display-mode: "form" }
import shutil, tempfile, transformers
from deltapack import hfout
dtype = torch.float16 if gpu else torch.float32
times = {"in memory": [], "via a folder on disk": []}
for _ in range(2):                   # the first run also warms up caches
    t = time.time(); m, tok = dp.load(base, delta, device=dev)
    if gpu: torch.cuda.synchronize()
    times["in memory"].append(time.time() - t); del m
    t = time.time(); d = tempfile.mkdtemp()
    hfout.export_folder(dp.open(base, delta, quiet=True), d + "/m")
    m = transformers.AutoModelForCausalLM.from_pretrained(d + "/m", dtype=dtype).to(dev)
    if gpu: torch.cuda.synchronize()
    times["via a folder on disk"].append(time.time() - t); shutil.rmtree(d); del m
    torch.cuda.empty_cache() if gpu else None
for k, v in times.items():
    print(f"{k:22s} {min(v):6.1f} s")'''),
    code('''# @title 6 · Generation speed { display-mode: "form" }
model, tok = dp.load(base, delta, device=dev)
x = tok.apply_chat_template([{"role": "user", "content": "Tell me a long story about a robot."}],
                            add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
model.generate(**x, max_new_tokens=8, do_sample=False, temperature=None, top_p=None, top_k=None)
t = time.time()
out = model.generate(**x, max_new_tokens=200, min_new_tokens=200, do_sample=False,
                     temperature=None, top_p=None, top_k=None)
if gpu: torch.cuda.synchronize()
tps = (out.shape[1] - x["input_ids"].shape[1]) / (time.time() - t)
print(f"{tps:.1f} tokens/s")'''),
    code('''# @title 7 · Report (copy this) { display-mode: "form" }
report = [f"deltapack {dp.__version__}, torch {torch.__version__}, transformers {transformers.__version__}",
          f"device: {gpu or 'CPU'} ({platform.processor() or platform.machine()})",
          f"models: {base_model} + {fine_tune}",
          *[f"model {k}: {v}" for k, v in results.items()],
          *[f"kind {k}: {v}" for k, v in kinds.items()],
          *[f"switch {k}: {v}" for k, v in swap.items()],
          *[f"load {k}: {min(v):.1f} s" for k, v in times.items()],
          f"generate: {tps:.1f} tokens/s"]
print("\\n".join(report))'''),
]


if __name__ == "__main__":
    notebook("quickstart.ipynb", QUICKSTART)
    notebook("lora_adapter.ipynb", LORA)
    notebook("gguf.ipynb", GGUF)
    notebook("gpu_check.ipynb", GPU, gpu=True)
    print("wrote 4 notebooks to", HERE)
