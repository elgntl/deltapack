# deltapack

**Ship a base model once, then each fine-tune as a small delta.**

A 7B fine-tune is a 15 GB download, or about 4 GB as a 4-bit copy. Many fine-tunes
change little of their base model. deltapack stores that change: download a 4-bit
**base pack** once, then each fine-tune of it is a **delta pack** that rebuilds it, in
most cases about as well as a plain 4-bit copy. A light fine-tune takes a few megabytes,
and one that changed a lot takes more: [ten random examples](https://github.com/elgntl/deltapack/blob/main/docs/real-finetunes.md).

![How deltapack works](https://raw.githubusercontent.com/elgntl/deltapack/main/docs/img/how-it-works.png)

**Try it in your browser, with nothing to install:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/quickstart.ipynb)

## Notebooks

Each one runs on Google Colab's free tier: press **Runtime → Run all**, or change the
model names in its form fields first.

| Notebook | What it does | |
|---|---|---|
| Quick start | base pack + delta for a real model, sizes, answers side by side, a web chat, save to Drive or share on Hugging Face | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/quickstart.ipynb) |
| LoRA adapters | turns a LoRA adapter into a delta and compares the answers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/lora_adapter.ipynb) |
| llama.cpp / Ollama | writes a GGUF file and chats with it in llama.cpp | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/gguf.ipynb) |
| GGUF model → delta | turns a GGUF fine-tune into a delta and compares the answers; can also write it as a safetensors model | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/from_gguf.ipynb) |
| GPU check | checks the GPU builds the same numbers as the CPU, and times loading and generation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/gpu_check.ipynb) |

For private or gated models (Llama, Gemma), add your Hugging Face token to Colab's 🔑 Secrets
as `HF_TOKEN`, or paste it into the hidden box of the token cell. It is used for that session
only and never saved in the notebook.

## Install

```bash
pip install "deltapack[torch]"
```

`[torch]` adds PyTorch and transformers, which `chat`, `serve` and `load` need.
Without it, packing and rebuilding need only NumPy. `[gguf]` adds what reading and writing
GGUF files (and `ollama`) needs, and `[all]` adds everything, signing included. On Linux without
an NVIDIA GPU, install the CPU build of PyTorch first; it is a much smaller download:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`deltapack doctor` checks your setup (processor, memory, packages, GPU, Ollama, disk space) and
prints the command that fixes anything missing.

## Quick start

Three commands. Models can be Hugging Face names or local folders:

```bash
deltapack base Qwen/Qwen2.5-0.5B-Instruct
deltapack make Qwen2.5-0.5B-Instruct.mbp huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3
deltapack get  Qwen2.5-0.5B-Instruct.mbp Qwen2.5-0.5B-Instruct-abliterated-v3.mdp -o abliterated/
```

This is a real run on a 4-core CPU, with the models already downloaded:

![Terminal: base, make, info, get](https://raw.githubusercontent.com/elgntl/deltapack/main/docs/img/term-quickstart.png)

- `base` makes the 4-bit base pack. It is published once.
- `make` makes the delta. Here it is **411 KB**: 46 tensors changed (stored as small
  low-rank updates) and 244 are unchanged.
- `get` rebuilds the fine-tune as a normal Hugging Face model folder, which
  `transformers` loads with `from_pretrained`. Every tensor and file is checked against
  the hashes in the packs.

A pack holds the model's config, tokenizer and chat template too, so the base
pack and a delta are all a user needs. A delta stores only what changed in those files:
fine-tunes often come with a tokenizer file of 3 to 11 MB that was just saved again, and
it takes less than 1 KB. Such deltas need deltapack 0.7 to open. Some fine-tunes are also
saved with one big table twice. The delta stores it once, and needs deltapack 0.7.1 to open.

### Try it without leaving the terminal

`chat` loads base + deltas and answers. Here the same base pack answers on its own,
then with the 411 KB delta on top:

![Terminal: chat with and without the delta](https://raw.githubusercontent.com/elgntl/deltapack/main/docs/img/term-chat.png)

Drop `-p` for an interactive chat. `--device cuda` uses a GPU.

### From Python

```python
import deltapack as dp

base  = dp.base("Qwen/Qwen2.5-0.5B-Instruct")                       # -> .mbp
delta = dp.make(base, "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3")  # -> .mdp
model, tokenizer = dp.load(base, delta)                             # transformers model
dp.get(base, delta, out="abliterated/")                             # model folder
```

`load` (and `chat`) build the weights in memory, straight on the GPU when PyTorch sees
one (`device="cpu"`, `"cuda"` or `"mps"` to choose), and write nothing to disk. The
numbers are bit for bit the ones `get` writes. On CPU this loads the 0.5B example in 3 s
instead of 7 s, and on Colab's T4 GPU in 1.7 s instead of 28 s. The
[GPU check notebook](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/gpu_check.ipynb) measures it on yours.

See [examples/quickstart.py](https://github.com/elgntl/deltapack/blob/main/examples/quickstart.py).

## How small, and how good?

### Ten fine-tunes picked at random

We drew ten public fine-tunes at random (135M to 1.1B parameters) and made a delta for each
with the default settings:

![Delta size of ten random fine-tunes as a share of a 4-bit copy](https://raw.githubusercontent.com/elgntl/deltapack/main/docs/img/real-finetunes.png)

| Fine-tune | Delta | 4-bit copy | Quality vs the 4-bit copy (KL) |
|---|---|---|---|
| [tinyllama-1.1b-chat-v1.0-arena-hh-dpo](https://huggingface.co/NicholasCorrado/tinyllama-1.1b-chat-v1.0-arena-hh-dpo) | 1.9 MB | 654 MB | same (0.051 vs 0.053) |
| [Oprius-3.0-1.1B](https://huggingface.co/zzzekryo/Oprius-3.0-1.1B) | 7.9 MB | 656 MB | same (0.048 vs 0.045) |
| [SmolLM2-FT-MyDataset-2026](https://huggingface.co/wfajri/SmolLM2-FT-MyDataset-2026) | 1.3 MB | 93.5 MB | same (0.363 vs 0.368) |
| [my-other-awesome-model](https://huggingface.co/qgallouedec/my-other-awesome-model) | 20.9 MB | 358 MB | same (0.149 vs 0.145) |
| [SmolLM2-135M-Instruct-pirate-frugl](https://huggingface.co/ambuj1/SmolLM2-135M-Instruct-pirate-frugl) | 8.4 MB | 92.2 MB | slightly better (0.304 vs 0.322) |
| [SmolLM2-FT1](https://huggingface.co/lgxz/SmolLM2-FT1) | 15.8 MB | 94.8 MB | slightly worse (0.226 vs 0.207) |
| [QwQ-0.5B-Distilled-SFT](https://huggingface.co/kz919/QwQ-0.5B-Distilled-SFT) | 84.8 MB | 362 MB | same (0.180 vs 0.180) |
| [TinyPoliticaLlama-1.1B](https://huggingface.co/h4rz3rk4s3/TinyPoliticaLlama-1.1B) | 373 MB | 654 MB | same (0.031 vs 0.033) |
| [qwen2.5_0.5b_llamafac_130k-stack](https://huggingface.co/ahmedheakl/qwen2.5_0.5b_llamafac_130k-stack) | 320 MB | 439 MB | slightly worse (0.018 vs 0.017) |
| [LittleLamb](https://huggingface.co/MultiverseComputingCAI/LittleLamb) | 206 MB | 222 MB | same (0.127 vs 0.127) |

The middle of the ten is 13% of a 4-bit copy, and seven are under 25%. The more a fine-tune
changes, the bigger its delta, and deltapack doesn't help when the layers have other sizes
than the base's (LittleLamb). KL is the distance from the original fine-tune's answers: lower
is better, and "same" means within 5%.

We fixed what this test showed. 0.7.1 stores a table that a file holds twice only once:
qwen2.5_0.5b_llamafac_130k-stack went from 464 to 320 MB. 0.7.2 keeps small changes that
rounding used to lose: SmolLM2-FT1 went from 0.285 to 0.226, close to its 4-bit copy.
[How they were picked, and what went wrong](https://github.com/elgntl/deltapack/blob/main/docs/real-finetunes.md).

### A 7B model, and an image model

Measured on Qwen2.5-7B-Instruct and its abliterated fine-tune, on CPU:

![Download size for one more 7B fine-tune](https://raw.githubusercontent.com/elgntl/deltapack/main/docs/img/sizes-7b.png)

![Quality compared with a plain 4-bit copy](https://raw.githubusercontent.com/elgntl/deltapack/main/docs/img/quality-7b.png)

The delta costs 2.0 MB instead of 4.05 GB and is as close to the original fine-tune as
a plain 4-bit copy. With the base pack alone and no delta, the model is the Instruct
model, which refuses; with the delta, it answers like the fine-tune.

| Fine-tune | Delta | Smaller than a 4-bit copy by | Quality vs a plain 4-bit copy |
|---|---|---|---|
| Qwen2.5-7B-Instruct → abliterated | 2.0 MB | 1975× | same (chat KL 0.202 vs 0.205) |
| Qwen2.5-7B-Instruct → Uncensored (SFT + DPO) | 22.6 MB | 179× | same (chat KL 0.174 vs 0.175) |
| SD1.5 UNet → DreamShaper-8 | 210 MB | 2.2× | same style (below); noise error 0.079 vs 0.077 |

These three were measured with deltapack 0.2. Since 0.3, base packs are more accurate:

### Base pack quality

A base pack is a 4-bit copy of the model: each group of 32 weights shares one scale.
Since 0.3, `base` tries several scales for each group and keeps the one with the least
error. Before that, groups were 64 weights and the scale came from the largest weight
alone. Since 0.4, the output layer (the one that picks the next word) is kept at
8 bits, as llama.cpp does; `--output-bits 4` keeps it 4-bit for the smallest pack.
Perplexity in llama.cpp (WikiText-2, 30 × 512 tokens; lower is better):

| Qwen2.5-0.5B-Instruct | Perplexity | Size |
|---|---|---|
| original, 16-bit | 13.85 | 988 MB |
| deltapack 0.2 base pack (group 64) | 18.80 | 274 MB |
| deltapack 0.3 base pack (group 32, scale search) | 16.29 | 290 MB |
| **deltapack 0.4 base pack** (+ 8-bit output layer) | **15.76** | 358 MB |
| llama.cpp `Q4_0`, 4-bit everywhere (`--pure`) | 16.52 | 284 MB |
| llama.cpp `Q4_0` default (8-bit output layer) | 15.83 | 352 MB |

This small model's output layer is large (a 152k-word vocabulary), so 8 bits cost
68 MB here; on a 7B model they cost about 6%. Exported with `deltapack gguf`, the 0.4
base pack is the same size as llama.cpp's default file and more accurate.

On SmolLM2-360M it goes from 16.45 to 14.50. Base packs made with 0.2 still work,
and so do deltas made for them. A delta has to be remade only if you move it to a new
base pack.

### Image models too

Stable Diffusion 1.5's UNet as the base pack, DreamShaper-8 as a 210 MB delta. Same
prompts and seeds in every column:

![DreamShaper-8: reference, base, plain 4-bit, deltapack](https://raw.githubusercontent.com/elgntl/deltapack/main/docs/img/sd-dreamshaper.jpg)

The base alone draws in SD1.5's style; with the delta it matches DreamShaper as closely
as a plain 4-bit copy does. Full results: [docs/eval3-results.md](https://github.com/elgntl/deltapack/blob/main/docs/eval3-results.md).

## Stacking deltas

A delta can sit on another delta: pretrained → Instruct → your fine-tune.
Publish one pretrained base pack and every model built on it.

```bash
deltapack base Qwen/Qwen2.5-7B
deltapack make Qwen2.5-7B.mbp Qwen/Qwen2.5-7B-Instruct
deltapack make Qwen2.5-7B.mbp huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2 --on Qwen2.5-7B-Instruct.mdp
deltapack get  Qwen2.5-7B.mbp Qwen2.5-7B-Instruct.mdp Qwen2.5-7B-Instruct-abliterated-v2.mdp -o abl/
```

![Deltas stack](https://raw.githubusercontent.com/elgntl/deltapack/main/docs/img/chain-7b.png)

Each delta is bound to its exact parent, so a skipped or reordered delta is refused
with a clear message.

## Strength and merging

Turn a delta up or down without making a new one. `--strength` works with `chat`,
`get`, `gguf`, and `load` in Python: 1 is the delta as made, 0.5 halfway, 0 off, above 1
stronger.

```bash
deltapack chat Qwen2.5-0.5B-Instruct.mbp Qwen2.5-0.5B-Instruct-abliterated-v3.mdp --strength 0.5
```

`merge` makes one delta out of several made for the same base. Each counts in full
unless you give strengths:

```bash
deltapack merge Qwen2.5-0.5B-Instruct.mbp abliterated.mdp python-lora.mdp -o both.mdp
deltapack merge Qwen2.5-0.5B-Instruct.mbp abliterated.mdp python-lora.mdp -o both.mdp --strength 1,0.5
deltapack merge Qwen2.5-0.5B-Instruct.mbp abliterated.mdp -o half.mdp --strength 0.5
```

Low-rank and sparse updates merge exactly (their ranks add up), and a tensor that only one
delta changes at strength 1 is copied as it is. A low-rank update also stays exact next to a
delta that changes at most 1/8 of a tensor's weights; that takes more space than 4-bit codes,
in the delta and in a GGUF made from it. Other changes are added up and rounded to the base's
4-bit steps, so that on average each one arrives at the strength you gave.

On Qwen2.5-0.5B-Instruct, the abliterated delta (411 KB) merged with a Python LoRA delta
(17.7 MB) gives one 18.1 MB delta that answers the exam question and writes the code. At
strength 0.5 the abliterated delta no longer refuses but still warns.

## Models that changed a lot

*New in 0.11.*

A fine-tune that was trained in full changes every weight, and then its delta is large. For those
there is `auto-v3`. It lets the fine-tune write some texts, measures which layers, rows and columns
matter for its answers, and spends the bytes there:

```bash
deltapack make base.mbp ./fine-tune --method auto-v3
```

| Fine-tune | 4-bit copy | `auto` (default) | `auto-v3` |
|---|---|---|---|
| SmolLM2-135M-Instruct | 93.4 MB, KL 0.208 | 46.4 MB, KL 0.221 | **31.3 MB, KL 0.041** |
| Qwen2.5-0.5B-Instruct | 357.7 MB, KL 0.120 | 178.9 MB, KL 0.121 | **88.8 MB, KL 0.033** |
| QwQ-0.5B-Distilled-SFT | 362.0 MB, KL 0.202 | 85.2 MB, KL 0.210 | **62.8 MB, KL 0.060** |
| SmolLM2-FT1 | 94.8 MB, KL 0.288 | 16.0 MB, KL 0.274 | **16.0 MB, KL 0.049** |

KL is the distance from the original fine-tune's word probabilities; 0 is identical.

- **It takes longer:** 2 to 6 minutes for these on 4 CPU cores, and 7 to 9 GB of memory. It needs
  `deltapack[torch]` and a text model that Transformers can run.
- **Small edits** such as LoRA or abliteration gain nothing. `auto-v3` stores them just like `auto`.
- **To open the delta**, deltapack 0.11 or later is enough, without PyTorch. Its layers are 8-bit,
  so a GGUF file made from it is larger.
- `--target-size` and `--max-kl` work with it, too.

[How it works, and how the rules were chosen](https://github.com/elgntl/deltapack/blob/main/docs/auto-v3.md)

## Size and quality limits

*New in 0.6.*

Tell `make` how big the delta may be, or how close it must stay to the fine-tune:

```bash
deltapack make base.mbp ./fine-tune --target-size 50MB
deltapack make base.mbp ./fine-tune --max-kl 0.2 --eval-text prompts.txt
```

- **`--target-size`** is a hard limit on the file. `make` saves the fine-tune's changes
  first, then uses the space where it helps most.
- **`--max-kl`** runs both models on your prompts (one per line) and writes the delta only
  if their answers stay that close. 0 is identical. A 4-bit copy always differs a little:
  on Qwen2.5-0.5B, the 411 KB abliterated delta scores 0.13 on four short questions. A
  limit of 0.2 keeps that delta, 0.1 gives a 179 MB one, and 0.02 stops with a message.
  It needs `deltapack[torch]` and memory for the full model.

Both use the `auto-v2` method, unless you add `--method auto-v3`. It helps most when a fine-tune adds a few tokens to the
vocabulary (3.4 KB instead of 2.2 MB in our test) or changes a few rows or weights. On
ordinary fine-tunes it gives the same size as `auto` and takes longer, so `auto` stays the
default. Deltas that use its new kinds need deltapack 0.6 or later to open; `deltapack get` turns
them into a normal model folder for anything else.

For a family of related models, `collection` picks what each one builds on:

```bash
deltapack collection ./pretrained ./instruct ./arabic ./medical -o ./family
```

[The guide](https://github.com/elgntl/deltapack/blob/main/docs/adaptive.md) has the details and the measurements.

## LoRA adapters

`make` also takes a LoRA adapter (a PEFT folder or Hugging Face name) instead of a full
fine-tune. The adapter already is a low-rank update, so it is stored as it is: no
merging, no original weights needed, and it takes a few seconds.

```bash
deltapack make Qwen2.5-0.5B-Instruct.mbp mavrii-dev/qwen2.5-0.5b-instruct-python-lora
```

On that real rank-16 adapter, every stored update matches the adapter to within fp16
rounding. Base pack + delta is as close to the adapter on the original model as a plain
4-bit copy of the merged model (chat KL 0.195 vs 0.189, with a 0.2 base pack). Adapters can be stacked
on other deltas with `--on`. DoRA and bias-training adapters are refused, because
they can't be stored exactly.

## GGUF models

*New in 0.9.*

Many fine-tunes are easiest to find as GGUF files, the format of llama.cpp, Ollama and LM
Studio. `make` takes one like any other fine-tune, from Hugging Face or from your disk:

```bash
pip install "deltapack[gguf]"
deltapack base Qwen/Qwen2.5-0.5B-Instruct
deltapack make Qwen2.5-0.5B-Instruct.mbp mradermacher/Qwen2.5-0.5B-Instruct-abliterated-v3-GGUF/Qwen2.5-0.5B-Instruct-abliterated-v3.Q8_0.gguf
```

A GGUF file is usually rounded, so its weights differ from the base model's almost
everywhere, and a delta of those differences would mostly hold rounding noise. deltapack
rounds the base model the same way as the file instead: a weight that lands on the same
value did not change. What remains are the fine-tune's changes.

| Fine-tune | Made from | Delta | KL to the real fine-tune |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct → abliterated | original | 0.41 MB | 0.632 |
| | GGUF, `Q4_K_M` | 0.41 MB | 0.632 |
| Qwen2.5-0.5B-Instruct + Python LoRA, merged | original | 5.4 MB | 0.364 |
| | GGUF, `Q5_0` | 5.4 MB | 0.325 |
| | the same file without this step | 73.5 MB | 0.697 |
| SmolLM2-135M → Instruct (retrained completely) | original | 47.5 MB | 0.357 |
| | GGUF, `Q8_0` | 46.0 MB | 0.387 |
| | GGUF, `Q4_K_M` | 45.0 MB | 0.514 |

KL is the distance from the real fine-tune's answers, with the delta on its 4-bit base pack:
lower is better. Most of it comes from the 4-bit base itself. A small change comes out of a
GGUF file as well as out of the original. A complete retrain keeps most of its quality from
`Q8_0` and loses more from 4 bits. The first and last files are other people's from Hugging
Face; we rounded the LoRA one ourselves.

`from-gguf` writes a GGUF file as a normal safetensors model folder, for transformers,
training or merging:

```bash
deltapack from-gguf model.Q8_0.gguf --base Qwen/Qwen2.5-0.5B-Instruct -o model/   # rounding taken out
deltapack from-gguf model.Q8_0.gguf -o model/                                     # as it is in the file
```

- Name the base model in its original form, not as a GGUF. `make` finds it by itself if the
  base pack was made from a Hugging Face name; otherwise add `--base-weights FOLDER`.
- Pick the largest file you can: `Q8_0` is best. For a small change even
  `Q2_K` works: an abliterated SmolLM2-135M-Instruct written from its `Q2_K` file with `--base`
  answers like the original (KL 0.0001), and without `--base` it doesn't (0.55).
- Comparing with the base takes longer than a delta from an original: here about 27 seconds on
  4 CPU cores, and up to a few minutes per billion parameters.
- Works with every type of file from `Q2_K` to `Q8_0`, `IQ4_NL`, `IQ4_XS` and the unrounded
  ones, with or without an importance matrix, and with split files. Supported models: Llama,
  Mistral, Qwen2/Qwen3, Gemma (1, 2 and 3) and Phi-3.

## Model updates

A new version of a model you already shipped can go out as a delta on the old pack:

```bash
deltapack make model-v1.mbp org/model-v2 -o v1-to-v2.mdp      # the update
deltapack get model-v1.mbp v1-to-v2.mdp -o model-v2.mbp       # users: bake it in
```

A new version of a fine-tune is a delta on top of the old one:
`deltapack make BASE.mbp new-finetune --on old.mdp`.

How much this saves depends on how much changed. Updates that touch part of a model
(a safety fix, a patched layer) save the most. A retrain that moves every weight saves
little: between two SmolLM2-360M training checkpoints (step 2.40M → 2.56M) the
update is 215 MB against 231 MB for a new base pack, and as close to the new
checkpoint (KL 0.0956 vs 0.0962). Weights that moved far get their own 4-bit scale
in the delta instead of the old pack's (since 0.4), which is what keeps it as
accurate. For a change like that a new base pack is simpler to ship; `make` says so
when a delta comes out that big. Deltas made for the old version have to be remade
for the new one.

## Sharing on Hugging Face

`push` uploads a pack to a Hugging Face repo, `you/<pack name>-deltapack` unless you
name one, and writes the repo's model card: how to use it, what it goes on, and the
original model's license and link. Anyone can then use it by name: `chat`, `get`,
`serve`, `gguf` and `ollama` take `org/repo` wherever they take a pack file. Given a
delta, they download it together with everything it goes on: the base pack, and any
deltas in between. Each piece is found by its fingerprint, so a delta in your repo can
build on a base pack in someone else's.

```bash
hf auth login                 # once, with a write token
deltapack push Qwen2.5-0.5B-Instruct.mbp                       # -> you/Qwen2.5-0.5B-Instruct-deltapack
deltapack push Qwen2.5-0.5B-Instruct-abliterated-v3.mdp        # -> you/Qwen2.5-0.5B-Instruct-abliterated-v3-deltapack

deltapack chat you/Qwen2.5-0.5B-Instruct-abliterated-v3-deltapack   # anyone, later
```

The base pack is downloaded once and reused by every delta that goes on it, offline
too. A base pack already on your computer (next to the delta, in the current folder,
or downloaded before) is used instead of downloading it again. `deltapack list` shows
the packs here and the ones downloaded; `pull` only downloads, and prints the paths.
A card you wrote yourself keeps its text: `push` only updates its deltapack part.

`search` lists the deltas on Hugging Face that go on a base pack you have, and the
deltas that go on those:

```bash
deltapack search Qwen2.5-0.5B-Instruct.mbp
deltapack search                      # every repo with deltapack packs
```

It finds packs uploaded with `push` from version 0.4 on (their cards carry the tag it
looks for).

## Serving many fine-tunes from one model

`serve` runs a chat page and an OpenAI-compatible server. The base stays in memory
once and each delta is a model name, so a request picks the model it wants. How long
switching takes depends on the delta:

| Delta | What `serve` does | Qwen2.5-1.5B on a 4-core CPU |
|---|---|---|
| made from a LoRA (`lowrank`) | keeps it beside the base and adds its effect as the model runs; no weight is rewritten | 0.1 s the first time, then about 1 ms |
| anything else | rewrites the tensors that delta changes; the weights are then bit-identical to loading that model alone | 4 to 10 s |

A delta beside the base answers like the same model loaded whole, up to rounding: a long
answer can still take another word here and there. `serve` keeps recently used ones in
memory, up to a quarter of the model's size. A LoRA on top of a full fine-tune
(`chat=instruct.mdp,lora.mdp`) works the same way, so switching between two LoRAs on one
fine-tune is just as quick.

Give it deltas (files or Hugging Face names) and it finds their base:

```bash
pip install "deltapack[torch]"
deltapack serve abl=Qwen2.5-0.5B-Instruct-abliterated-v3.mdp py=python-lora.mdp
```

Open http://localhost:8000/ to chat. Pick a model, turn its **strength** up or down,
and **compare** two models' answers to the same message side by side, here the
abliterated delta and the base model it was made from:

![The chat page: a delta and its base answering side by side](https://raw.githubusercontent.com/elgntl/deltapack/main/docs/img/web-chat.png)

From code, it is the OpenAI API:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
r = client.chat.completions.create(model="abl", messages=[{"role": "user", "content": "Hi!"}])
```

The models are `base`, `abl` and `py`; `/v1/chat/completions` and `/v1/completions`
both stream with `"stream": true`. A request can scale a delta with
`extra_body={"strength": 0.5}` (0 is the base model, 1 the delta as made). A chain is
one name: `chat=instruct.mdp,abl.mdp`. Requests run one at a time, so this suits a
few users or testing deltas side by side, not heavy traffic. `--api-key` (or
`DELTAPACK_API_KEY`) requires a key, which the chat page asks for; `--host 0.0.0.0`
opens it to your network, and `--max-tokens N` caps every reply.

## llama.cpp and Ollama

With [Ollama](https://ollama.com/download) running, one command adds a fine-tune to it:

```bash
pip install "deltapack[gguf]"
deltapack ollama Qwen2.5-0.5B-Instruct-abliterated-v3.mdp     # a file, or a Hugging Face name
ollama run qwen2.5-0.5b-instruct-abliterated-v3
```

It writes a GGUF file, adds it with `ollama create` (the name comes from the
fine-tune; `--name` picks another, and `--strength 0.5` makes a `:strength-0.5` tag),
and deletes the file, since Ollama keeps its own copy. Ollama uses the model's own chat
template. To keep the file, add `--keep DIR`, or write it yourself: `gguf` writes base +
deltas as one GGUF file for llama.cpp, Ollama, LM Studio and anything else that reads
GGUF, plus an Ollama `Modelfile`:

```bash
deltapack gguf Qwen2.5-0.5B-Instruct-abliterated-v3.mdp -o qwen-abl.gguf
```

There is no requantizing of the base: the pack's 4-bit numbers are copied straight
into GGUF's `Q4_0` type (and its 8-bit output layer into `Q8_0`), so every one of them
is identical. Tensors that a delta changes with a low-rank update on top are merged and
stored as 8-bit (`Q8_0`): rounding them back to 4 bits would undo most of a small
change. Here that makes the file 411 MB instead of 352 MB. With `--lora`, those updates stay exact instead, in a
separate `qwen-abl.lora.gguf` for llama.cpp's `--lora` (Ollama no longer loads LoRA
adapters), and the main file stays 4-bit. `--adapter-only` writes just that small
file, so one base GGUF can serve many deltas.

Tested on Qwen2.5-0.5B-Instruct (llama.cpp perplexity, WikiText-2, 30 × 512 tokens):

| | llama.cpp | deltapack (same weights) |
|---|---|---|
| base pack (352 MB) | 15.76 | 15.71 |
| + abliterated delta, merged file (411 MB) | 16.11 | 16.06 |
| + abliterated delta, `--lora` adapter (354 KB) | 16.12 | 16.06 |
| + Python LoRA delta, merged file (531 MB) | 15.82 | 15.80 |
| + Python LoRA delta, `--lora` adapter (17.6 MB) | 15.86 | 15.80 |

The small gap is llama.cpp's own 8-bit activation math. In Ollama, the base file
refuses to help with cheating on an exam or shoplifting, and the merged abliterated
file answers both.

Supported: Llama, Mistral, Qwen2/Qwen3, Gemma (1, 2 and 3) and Phi-3, each checked
tensor by tensor against llama.cpp's own converter. `--merge-type q6_k` stores merged
tensors in 6 bits where it can: on TinyLlama-1.1B with a LoRA it made the file 3.6%
smaller but kept less of the delta (KL to the exact merge 0.0029, against 0.0005 for the
default 8 bits and 0.008 with no delta at all), so it is off by default.
Settings and the tokenizer come from llama.cpp's own converter, which `gguf` downloads
once (pinned version; `--llama-cpp DIR` uses a checkout).

## Commands

| Command | What it does |
|---|---|
| `deltapack chat PACK ...` | chat in the terminal |
| `deltapack serve [NAME=]PACK ...` | chat page and OpenAI-compatible server, one model per delta |
| `deltapack ollama PACK ...` | add to Ollama in one step |
| `deltapack get PACK ... -o OUT` | rebuild as a model folder, or a 4-bit `.mbp` if `OUT` ends in `.mbp` |
| `deltapack gguf PACK ... -o OUT.gguf` | one GGUF file for llama.cpp / Ollama |
| `deltapack base MODEL` | 4-bit base pack (`.mbp`) from a folder or Hugging Face name |
| `deltapack make BASE FINETUNE [--on DELTA ...]` | delta pack (`.mdp`) from a model, a LoRA adapter or a GGUF file |
| `deltapack from-gguf FILE.gguf [--base MODEL] [-o OUT]` | a GGUF file as a safetensors model folder |
| `deltapack collection MODEL MODEL ... -o FOLDER` | one base pack and a delta for each other model |
| `deltapack merge BASE DELTA DELTA ... -o OUT.mdp` | one delta from several (optional `--strength a,b`) |
| `deltapack info PACK` | what a pack holds and what it goes on |
| `deltapack list` | packs here and downloaded |
| `deltapack push PACK [you/repo]` | upload a pack to Hugging Face |
| `deltapack search PACK` | find deltas on Hugging Face for a base pack |
| `deltapack pull PACK` | only download a delta and the base it goes on |
| `deltapack doctor` | check your setup |

A `PACK` is a `.mbp`/`.mdp` file or a pack on Hugging Face (`org/repo`, or
`org/repo/file.mdp` for a repo with several). `PACK ...` is a delta alone (its base is
found by itself) or a base pack and deltas, in order. `--strength X` (`chat`, `serve`
requests, `get`, `gguf`, `ollama`) scales the last delta. `deltapack -h` and
`deltapack COMMAND -h` list every option.

### Which method?

`make` picks a method for each tensor by itself (`--method auto`). You rarely need
to choose:

| Method | What it stores | Use it when |
|---|---|---|
| `auto` (default) | a small low-rank update where the change fits one, new 4-bit codes elsewhere | always, unless you have a reason |
| `auto-v2` | also tries added or changed rows, single weights, and low-rank plus single weights | you set a size or quality limit, or added a few tokens (needs 0.6 to open) |
| `auto-v3` | as `auto`, and finer codes where they matter for the model's answers | the fine-tune changed a lot ([more](#models-that-changed-a-lot); needs 0.11 to open) |
| `grid4` | new 4-bit codes on the base's grid; the result is a plain 4-bit model | the original base weights are not available |
| `lowrank` | low-rank factors only (like a LoRA) | you want to serve it as an adapter (`export-lora`) |
| `sign1` | 1-bit signs | experiments |

`auto` needs the original weights of the model the delta goes on. When the base pack
was made from a Hugging Face name, `make` downloads them by itself; otherwise pass
`--base-weights FOLDER`. Without them `make` uses `grid4`, which always works but
makes larger deltas and loses part of very small changes.

## Advanced

These commands are for measuring, tuning and serving:

- **Tuning:**
  - `measure` checks whether a pair is worth a delta.
  - `pick-base` chooses the best base for a group of models.
  - `calibrate` with `--calib` gives calibrated, more accurate packs.
  - `--gate-kl` refuses a delta that is too far from the fine-tune.
- **Signing:** `keygen`, `sign` and `verify --pubkey` sign packs with ed25519.
- **Serving:**
  - `export-lora` turns a low-rank delta into a PEFT LoRA adapter.
  - `deltapack/runtime.py` swaps deltas on a live model and serves several as stacked adapters.

The file format and every numeric definition are in [SPEC.md](https://github.com/elgntl/deltapack/blob/main/SPEC.md). Evaluation
details:
- [Ten random fine-tunes](https://github.com/elgntl/deltapack/blob/main/docs/real-finetunes.md)
- [auto-v3](https://github.com/elgntl/deltapack/blob/main/docs/auto-v3.md)
- [0.5B results](https://github.com/elgntl/deltapack/blob/main/docs/eval-results.md)
- [7B, image and chain results](https://github.com/elgntl/deltapack/blob/main/docs/eval3-results.md)

### Speed

deltapack looks at the computer first and uses what is there. Every command starts with a line
that says what it found, numbers its steps, and shows a bar that keeps moving:

```
deltapack 0.11.0 · 4 CPU cores · 16 GB memory (15 GB free) · no CUDA graphics card
[1/4] Getting the models
[2/4] Checking the original weights: 0.5 s
[3/4] Comparing and compressing  ━━━━━━━━━━━━━━━━━───────  75%, 0:02, 0:01 left, 158 million weights/s
```

In a log file or CI it writes a line per step and one every 15 seconds instead. `-q` shows
nothing.

- **All CPU cores:** several tensors at once, and the parts of a large one too. If there is
  little free memory it uses fewer. `--threads N` or `DELTAPACK_THREADS=N` sets the number.
- **NVIDIA GPU:** `base`, `make` and `merge` do their math on it when the model is large enough
  for that to pay off (from about 0.5 billion weights on 4 CPU cores). This needs a PyTorch with
  CUDA. `--device cuda` always uses the GPU, `--device cpu` never does; `DELTAPACK_DEVICE` does
  the same from Python. Compressing, reading and writing stay on the CPU, so a base pack gains
  most: with Colab's T4 and its 2 CPU cores, 26 s become 12 s for a 0.5B model. A delta of a full
  retrain takes 120 s instead of 159 s.
- **The files don't depend on it:** any number of cores and any device give the same files, byte
  for byte. Before the GPU is used, it has to round exactly like the CPU in a short test. If it
  doesn't, or runs out of memory, the CPU does the work.

On 4 CPU cores, without a GPU:

| | 0.9.1 | 0.10.0 |
|---|---|---|
| Base pack of Qwen2.5-0.5B-Instruct | 9.7 s | 7.0 s |
| Delta: abliterated | 5.2 s | 3.6 s |
| Delta: retrained completely (0.5B) | 4 min 24 s | 40 s |
| Delta: retrained completely (135M) | 70 s | 10 s |
| Merge of two retrained deltas (135M) | 62 s | 14 s |
| Rebuild a retrained model with `get` (135M) | 4.6 s | 1.8 s |
| Load a retrained model in Python (135M, without PyTorch's start) | 2.8 s | 1.2 s |
| Delta: abliterated, from its `Q4_K_M` GGUF file (0.5B) | 54 s | 27 s |
| GGUF export, `q6_k` (0.5B) | 16 s | 8 s |
| A `Q4_K_M` GGUF file as safetensors with `from-gguf` (0.5B) | 38 s | 24 s |

Deltas made by 0.10 hold the same weights as those made by 0.9.1, in slightly smaller files, and
0.9.1 can read them. [How it was measured](https://github.com/elgntl/deltapack/blob/main/docs/speed-0.10.md).

### Memory

Models are read one tensor at a time, and since 0.9.1 each tensor a few rows at a time. What
`base` and `make` need depends on the model's largest table, not on its size. Peak memory on
4 CPU cores, without the model files, which are mapped from the disk:

| | 0.9.0 | 0.9.1 |
|---|---|---|
| Base pack of Qwen2.5-0.5B-Instruct | 1.7 GB | 0.2 GB |
| Delta: abliterated | 2.4 GB | 0.5 GB |
| Delta: retrained completely | 2.6 GB | 0.7 GB |
| Delta: the same, from its `Q4_K_M` GGUF | 3.7 GB | 1.2 GB |
| Delta: retrained, with the output layer stored apart | 3.9 GB | 0.7 GB |
| Base pack with the largest tables of a 7B | 6.4 GB | 0.9 GB |
| Delta with the largest tables of a 7B, retrained | about 16 GB* | 2.0 GB |
| Delta: the same, from its `Q8_0` GGUF | about 15 GB* | 3.2 GB |

\* Worked out from the 0.5B runs: more than the 15 GB of our test machine. The tables of the
7B (152,064 × 3,584) were filled with random weights.

The files are the same as before, byte for byte. About 0.4 GB of this goes to compressing on
4 cores at once; on fewer cores it is less. `auto-v2`, which `--target-size` and `--max-kl`
use, and packs made with `--calib` still hold whole tensors.

0.10 works on several tensors at once and needs about as much: 0.6 GB for the delta that was
retrained completely, and 2.1 GB for the one with the largest tables of a 7B. With more cores it
can be more, but the tensors side by side take at most a quarter of the free memory.

## Development

```bash
git clone https://github.com/elgntl/deltapack && cd deltapack
pip install -e '.[all,test]'
python -m pytest -q
```

The README images are drawn by `docs/img/make_images.py`. Its numbers come from the
measured results in `docs/eval3/` and `docs/real-finetunes.json`, and the terminal images are real transcripts.
The Colab notebooks are written by `notebooks/make_notebooks.py`.

## License

deltapack is free for **noncommercial** use: personal projects, research,
study, hobby use, and use by schools, charities, public research organizations
and government institutions. It is licensed under the
[PolyForm Noncommercial License 1.0.0](https://github.com/elgntl/deltapack/blob/main/LICENSE).

**Commercial use needs a separate license.** If your company wants to use
deltapack commercially, contact me on LinkedIn:
https://www.linkedin.com/in/elgntl/
