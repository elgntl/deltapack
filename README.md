# deltapack

**Ship a base model once, then each fine-tune as a small delta.**

A 7B fine-tune is a 15 GB download, or about 4 GB as a 4-bit copy. Most fine-tunes
change little of their base model. deltapack stores that change: download a 4-bit
**base pack** once, then each fine-tune of it is a **delta pack** of a few megabytes
that rebuilds it at the same quality as a plain 4-bit copy.

![How deltapack works](https://raw.githubusercontent.com/elgntl/deltapack/main/docs/img/how-it-works.png)

## Install

```bash
pip install "deltapack[torch]"
```

`[torch]` adds PyTorch and transformers, which `chat` and `load` need. Without it,
packing and rebuilding need only NumPy. `[gguf]` adds what the `gguf` export needs,
and `[all]` adds everything, signing included.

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
pack and a delta are all a user needs.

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
instead of 7 s; GPU speed is not measured yet.

See [examples/quickstart.py](https://github.com/elgntl/deltapack/blob/main/examples/quickstart.py).

## How small, and how good?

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

The more a fine-tune changes, the bigger its delta. A light edit costs megabytes. A heavy
full fine-tune costs about a third of a 4-bit copy (89.9 MB vs 263 MB at 0.5B).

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

## LoRA adapters

`make` also takes a LoRA adapter (a PEFT folder or Hugging Face name) instead of a full
fine-tune. The adapter already is a low-rank update, so it is stored as it is: no
merging, no original weights needed, and it takes about a second.

```bash
deltapack make Qwen2.5-0.5B-Instruct.mbp mavrii-dev/qwen2.5-0.5b-instruct-python-lora
```

On that real rank-16 adapter, every stored update matches the adapter to within fp16
rounding. Base pack + delta is as close to the adapter on the original model as a plain
4-bit copy of the merged model (chat KL 0.195 vs 0.189). Adapters can be stacked
on other deltas with `--on`. DoRA and bias-training adapters are refused, because
they can't be stored exactly.

## Model updates

A new version of a model you already shipped can go out as a delta on the old pack:

```bash
deltapack make model-v1.mbp org/model-v2 -o v1-to-v2.mdp      # the update
deltapack get model-v1.mbp v1-to-v2.mdp -o model-v2.mbp       # users: bake it in
```

A new version of a fine-tune is a delta on top of the old one:
`deltapack make BASE.mbp new-finetune --on old.mdp`.

How much this saves depends on how much changed. A retrain that moves every weight
saves little. Measured on SmolLM2-360M between two training checkpoints (step 2.40M →
2.56M), the update is 166 MB against 196 MB for a new pack, with the same quality
(perplexity 16.60 vs 16.47). Updates that touch part of a model (a safety fix, a
patched layer) save the most. Deltas made for the old version have to be remade for
the new one.

## Sharing on Hugging Face

`push` uploads a pack to a Hugging Face repo and lists it on the repo's model card.
`pull` downloads a delta together with everything it goes on: the base pack, and any
deltas in between. Each piece is found by its fingerprint, so a delta in your repo can
build on a base pack in someone else's.

```bash
huggingface-cli login                 # once, with a write token
deltapack push Qwen2.5-0.5B-Instruct.mbp you/qwen-packs
deltapack push Qwen2.5-0.5B-Instruct-abliterated-v3.mdp you/qwen-packs

deltapack pull you/qwen-packs/Qwen2.5-0.5B-Instruct-abliterated-v3.mdp   # anyone, later
```

`pull` prints the local paths and the `deltapack chat` command to run them. A card
you wrote yourself keeps its text: `push` only adds tags and a table of the packs.

## llama.cpp and Ollama

`gguf` writes base + deltas as one GGUF file, ready for llama.cpp, Ollama, LM Studio
and anything else that reads GGUF, plus an Ollama `Modelfile`:

```bash
pip install "deltapack[gguf]"
deltapack gguf Qwen2.5-0.5B-Instruct.mbp Qwen2.5-0.5B-Instruct-abliterated-v3.mdp -o qwen-abl.gguf
ollama create qwen-abl -f qwen-abl.Modelfile
```

There is no requantizing of the base: the pack's 4-bit numbers are copied straight
into GGUF's `Q4_0` type, so every one of them is identical. Only tensors that a delta
changes with a low-rank update on top are merged and requantized. With `--lora`, those
updates stay exact instead, in a separate `qwen-abl.lora.gguf` for llama.cpp's `--lora`
(Ollama no longer loads LoRA adapters). `--adapter-only` writes just that small file,
so one base GGUF can serve many deltas.

Tested on Qwen2.5-0.5B-Instruct (llama.cpp perplexity, WikiText-2, 30 × 512 tokens):

| | llama.cpp | deltapack (same weights) |
|---|---|---|
| base pack | 18.80 | 18.72 |
| + abliterated delta, merged file | 19.22 | 19.16 |
| + abliterated delta, `--lora` adapter (354 KB) | 19.24 | 19.16 |
| + Python LoRA delta, `--lora` adapter (17.6 MB) | 18.92 | 18.85 |

The small, even gap is llama.cpp's own 8-bit activation math. In Ollama, the base file
refuses a lock-picking question and the merged abliterated file answers it. Llama and Qwen2/Qwen3 models are supported.
Settings and the tokenizer come from llama.cpp's own converter, which `gguf` downloads
once (pinned version; `--llama-cpp DIR` uses a checkout).

## Commands

| Command | What it does |
|---|---|
| `deltapack base MODEL` | 4-bit base pack (`.mbp`) from a folder or Hugging Face name |
| `deltapack make BASE.mbp FINETUNE [--on DELTA ...]` | delta pack (`.mdp`) |
| `deltapack get BASE.mbp [DELTA ...] -o OUT` | rebuild as a model folder, or a 4-bit `.mbp` if `OUT` ends in `.mbp` |
| `deltapack info PACK` | what a pack holds and what it goes on |
| `deltapack chat BASE.mbp [DELTA ...]` | chat in the terminal |
| `deltapack gguf BASE.mbp [DELTA ...] -o OUT.gguf` | one GGUF file for llama.cpp / Ollama |
| `deltapack push PACK you/repo` | upload a pack to Hugging Face |
| `deltapack pull org/repo/file.mdp` | download a delta and the base it goes on |

Packs on Hugging Face can be named directly: `org/repo/file.mdp`.
`deltapack -h` and `deltapack COMMAND -h` list every option.

### Which method?

`make` picks a method for each tensor by itself (`--method auto`). You rarely need
to choose:

| Method | What it stores | Use it when |
|---|---|---|
| `auto` (default) | a small low-rank update where the change fits one, new 4-bit codes elsewhere | always, unless you have a reason |
| `grid4` | new 4-bit codes on the base's grid; the result is a plain 4-bit model | the original base weights are not available |
| `lowrank` | low-rank factors only (like a LoRA) | you want to serve it as an adapter (`export-lora`) |
| `sign1` | 1-bit signs | experiments |

`auto` needs the original weights of the model the delta goes on. When the base pack
was made from a Hugging Face name, `make` downloads them by itself; otherwise pass
`--base-weights FOLDER`. Without them `make` uses `grid4`, which always works but
makes larger deltas.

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
- [0.5B results](https://github.com/elgntl/deltapack/blob/main/docs/eval-results.md)
- [7B, image and chain results](https://github.com/elgntl/deltapack/blob/main/docs/eval3-results.md)

Models are read from `.safetensors` files, one tensor at a time: a 7B base pack was
built in 15 GB of RAM.

## Development

```bash
git clone https://github.com/elgntl/deltapack && cd deltapack
pip install -e '.[all,test]'
python -m pytest -q
```

The README images are drawn by `docs/img/make_images.py`. Its numbers come from the
measured results in `docs/eval3/`, and the terminal images are real transcripts.

## License

deltapack is free for **noncommercial** use: personal projects, research,
study, hobby use, and use by schools, charities, public research organizations
and government institutions. It is licensed under the
[PolyForm Noncommercial License 1.0.0](https://github.com/elgntl/deltapack/blob/main/LICENSE).

**Commercial use needs a separate license.** If your company wants to use
deltapack commercially, contact me on LinkedIn:
https://www.linkedin.com/in/elgntl/
