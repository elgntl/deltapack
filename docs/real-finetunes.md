# Ten real fine-tunes, picked at random (2026-12-23)

How small are deltas for the fine-tunes people really publish, and how good are they? The
earlier results used fine-tunes we chose. These ten were drawn at random, under rules fixed
before anything was measured, and every result is shown.

![Delta size as a share of a 4-bit copy](img/real-finetunes.png)

| Fine-tune | Base | Delta | 4-bit copy | Share | KL: delta | KL: 4-bit copy | KL: base alone |
|---|---|---|---|---|---|---|---|
| [NicholasCorrado/tinyllama-1.1b-chat-v1.0-arena-hh-dpo](https://huggingface.co/NicholasCorrado/tinyllama-1.1b-chat-v1.0-arena-hh-dpo) (0.7.2) | TinyLlama-1.1B-Chat-v1.0 | 1.9 MB | 654 MB | 0.3% | 0.051 | 0.053 | 0.071 |
| [zzzekryo/Oprius-3.0-1.1B](https://huggingface.co/zzzekryo/Oprius-3.0-1.1B) (0.7.0) | TinyLlama-1.1B-Chat-v1.0 | 7.9 MB | 656 MB | 1.2% | 0.048 | 0.045 | 0.755 |
| [wfajri/SmolLM2-FT-MyDataset-2026](https://huggingface.co/wfajri/SmolLM2-FT-MyDataset-2026) (0.7.2) | SmolLM2-135M | 1.3 MB | 93.5 MB | 1.4% | 0.363 | 0.368 | 0.373 |
| [qgallouedec/my-other-awesome-model](https://huggingface.co/qgallouedec/my-other-awesome-model) (0.7.2) | Qwen2.5-0.5B | 20.9 MB | 358 MB | 5.8% | 0.149 | 0.145 | 0.268 |
| [ambuj1/SmolLM2-135M-Instruct-pirate-frugl](https://huggingface.co/ambuj1/SmolLM2-135M-Instruct-pirate-frugl) (0.7.0) | SmolLM2-135M-Instruct | 8.4 MB | 92.2 MB | 9.1% | 0.304 | 0.322 | 1.454 |
| [lgxz/SmolLM2-FT1](https://huggingface.co/lgxz/SmolLM2-FT1) (0.7.2) | SmolLM2-135M | 15.8 MB | 94.8 MB | 17% | 0.226 | 0.207 | 0.564 |
| [kz919/QwQ-0.5B-Distilled-SFT](https://huggingface.co/kz919/QwQ-0.5B-Distilled-SFT) (0.7.2) | Qwen2.5-0.5B-Instruct | 84.8 MB | 362 MB | 23% | 0.180 | 0.180 | 0.480 |
| [h4rz3rk4s3/TinyPoliticaLlama-1.1B](https://huggingface.co/h4rz3rk4s3/TinyPoliticaLlama-1.1B) (0.7.2) | TinyLlama-1.1B-Chat-v1.0 | 373 MB | 654 MB | 57% | 0.031 | 0.033 | 0.630 |
| [ahmedheakl/qwen2.5_0.5b_llamafac_130k-stack](https://huggingface.co/ahmedheakl/qwen2.5_0.5b_llamafac_130k-stack) (0.7.2) | Qwen2.5-Coder-0.5B-Instruct | 320 MB | 439 MB | 73% | 0.018 | 0.017 | 2.056 |
| [MultiverseComputingCAI/LittleLamb](https://huggingface.co/MultiverseComputingCAI/LittleLamb) (0.7.1) | Qwen3-0.6B | 206 MB | 222 MB | 93% | 0.127 | 0.127 | n/a |

- **Delta:** the file `deltapack make` writes with its default settings, and the version that
  made it. We measure a fine-tune again when a new version changes its delta
  ([0.7.2](#before-and-after-072), [0.7.1](#before-and-after-071)). 0.7.2 changes nothing for
  the three with an older version: their layers are stored in other ways.
- **4-bit copy:** the same fine-tune as a base pack of its own, which is what you would
  download without deltapack. Tokenizer files are included on both sides.
- **KL:** how far the word probabilities are from the original fine-tune's; 0 is identical,
  lower is better. "Base alone" is the base pack without the delta.

## What it shows

- **Size:** the middle of the ten is 13% of a 4-bit copy. Seven are under 25%, five are
  under 10%, and two are over 70%. All ten together: 1.04 GB instead of 3.62 GB.
- **Quality:** all ten are within about 10% of the 4-bit copy's KL, some better and some worse.
- SmolLM2-FT-MyDataset-2026 says little about quality: its base alone scores the same.

## Before and after 0.7.2

SmolLM2-FT1 was clearly worse than its 4-bit copy (0.285 against 0.207), so we looked for the
reason. Its weights moved by about 0.014 of a 4-bit step. The base pack's steps are chosen to
fit the base's weights, which leaves few of them close to the point where they would round the
other way. So a small move rarely changed a code, and only 62% of the training arrived. 0.7.2
rounds with that in mind, and 97% arrives. The format is the same, and older versions open
these deltas.

| Fine-tune | Delta, 0.7.1 | Delta, 0.7.2 | KL, 0.7.1 | KL, 0.7.2 | Change | KL: 4-bit copy |
|---|---|---|---|---|---|---|
| SmolLM2-FT1 | 15.1 MB | 15.8 MB | 0.2831 ± 0.0093 | 0.2309 ± 0.0069 | -18.4% | 0.2255 |
| my-other-awesome-model | 19.4 MB | 20.9 MB | 0.1681 ± 0.0013 | 0.1637 ± 0.0024 | -2.6% | 0.1587 |
| QwQ-0.5B-Distilled-SFT | 84.5 MB | 84.8 MB | 0.1814 ± 0.0029 | 0.1771 ± 0.0025 | -2.4% | 0.1743 |
| SmolLM2-FT-MyDataset-2026 | 1.3 MB | 1.3 MB | 0.3899 ± 0.0011 | 0.3819 ± 0.0013 | -2.1% | 0.3871 |
| qwen2.5_0.5b_llamafac_130k-stack | 320 MB | 320 MB | 0.0172 ± 0.0009 | 0.0171 ± 0.0010 | -0.6% | 0.0162 |
| tinyllama-1.1b-chat-v1.0-arena-hh-dpo | 1.6 MB | 1.9 MB | 0.0548 | 0.0552 | +0.7% | 0.0572 |
| TinyPoliticaLlama-1.1B | 372 MB | 373 MB | 0.0309 | 0.0307 | -0.9% | 0.0314 |

These KL numbers use more questions than the first table (32, or 64 for SmolLM2-FT1), so they
differ from it. In the first five rows they are also averages. A few codes that round
differently can move a model's KL by several percent either way, without being better or worse.
To see past that luck, we made 6 or 8 versions of each delta with slightly shaken rounding; the
± is how much they differ. The two TinyLlama models and the 4-bit copies were scored once.

- **Clearly better:** SmolLM2-FT1. It is now close to its 4-bit copy.
- **Slightly better:** my-other-awesome-model and QwQ-0.5B-Distilled-SFT.
- **No real difference:** the other four. SmolLM2-FT-MyDataset-2026 scores 2% better, but its
  base alone scores about the same, so that says little.

The single 0.7.2 delta of qwen2.5_0.5b_llamafac_130k-stack in the first table was an unlucky
one: 0.018, where 0.7.1 had 0.017. On average the two versions are the same there.

The deltas get slightly bigger, because they carry more of the change. The new rounding needs
the base's original weights. `make` finds them by itself when it knows where the base came
from; without them, it rounds as before.

## Before and after 0.7.1

Version 0.7.1 fixes two problems this test showed. We then measured the three worst results
again, on the same questions:

| Fine-tune | Delta, 0.7.0 | Delta, 0.7.1 | KL, 0.7.0 | KL, 0.7.1 |
|---|---|---|---|---|
| qwen2.5_0.5b_llamafac_130k-stack | 464 MB (106%) | 320 MB (73%) | 0.017 | 0.017 |
| SmolLM2-FT1 | 14.9 MB (16%) | 15.1 MB (16%) | 0.285 | 0.285 |
| LittleLamb | 206 MB (93%) | 206 MB (93%) | 0.127 | 0.127 |

Only the first got better. Nothing in 0.7.1 was meant to help the other two.

- **The same table twice.** The base of qwen2.5_0.5b_llamafac_130k-stack uses one table as both
  its input and its output layer. The fine-tune's file has that table twice, with identical
  contents, and 0.7.0 stored both. 0.7.1 stores it once. In a random 100 fine-tunes of the same
  kind of base, 6 had two such tables that matched in the three places we compared. The 4-bit
  copy still holds the table twice; without that it would be about 362 MB, and the delta 88%
  of it.
- **Time.** `make` was slow when a big vocabulary changed, because one core compressed the
  whole table. 0.7.1 uses all cores. On 4 cores, making the QwQ-0.5B-Distilled-SFT delta went
  from 12 minutes 11 seconds to 3 minutes 33. Its delta is 1.6% bigger (84.5 instead of
  83.2 MB) and rebuilds exactly the same model. SmolLM2-FT1's extra 0.2 MB comes from the same
  change.

## Where deltapack does badly

- **qwen2.5_0.5b_llamafac_130k-stack (73%).** Training changed all of it, so its delta is
  still large.
- **LittleLamb (93%).** A compressed version of its base, with layers of other sizes. There
  is nothing to take a difference from, so the delta holds the whole model.

## How they were picked

The pool is the most downloaded public fine-tunes of eight small models, up to 100 for each,
that have a single `model.safetensors` and are not gated: 682 in all. The eight are
Qwen2.5-0.5B, its Instruct and Coder-Instruct versions, Qwen3-0.6B, SmolLM2-135M, its Instruct
version, SmolLM2-360M-Instruct and TinyLlama-1.1B-Chat. The 682 were put in random order and
taken from the top, skipping a fine-tune when:

1. its author was already in;
2. it isn't a text model of the base's own type that Transformers loads without extra code;
3. its weights aren't 16-bit or 32-bit floats;
4. it is over 4.6 GB;
5. it can't be read;
6. none of its weights differ from the base's.

Four were skipped on the way to ten:

| Skipped | Why |
|---|---|
| zzzekryo/Oprius-1.1B | same author as Oprius-3.0-1.1B |
| DuoNeural/Sub-Lattice-v3-Euclidean-17M | another model type |
| ahmedheakl/asm2asm-qwen2.5coder-0.5b-500k-2ep-tokenizer | same author as qwen2.5_0.5b_llamafac_130k-stack |
| davanstrien/test-unsloth-datasets-metadata | identical to its base |

## How quality was measured

The original fine-tune answered 16 chat questions from UltraChat, with up to 64 tokens each.
Every model then read those answers, and its probabilities for each next token were compared
with the original's. That is about 1,000 tokens per fine-tune, so small differences are noise.
All ten are small models (135M to 1.1B parameters), and everything ran on a CPU. Larger models
may behave differently.

The numbers are in [real-finetunes.json](real-finetunes.json), with the 0.7.0 results of the three
under `with_0.7.0`. To measure another pair:

```bash
python scripts/eval_real.py BASE_REPO FINETUNE_REPO --work DIR --prompts ultrachat_test_gen.parquet
```
