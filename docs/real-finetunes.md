# Ten real fine-tunes, picked at random (2026-12-23)

How small are deltas for the fine-tunes people really publish, and how good are they? The
earlier results used fine-tunes we chose. These ten were drawn at random, under rules fixed
before anything was measured, and every result is shown.

![Delta size as a share of a 4-bit copy](img/real-finetunes.png)

| Fine-tune | Base | Delta | 4-bit copy | Share | KL: delta | KL: 4-bit copy | KL: base alone |
|---|---|---|---|---|---|---|---|
| [NicholasCorrado/tinyllama-1.1b-chat-v1.0-arena-hh-dpo](https://huggingface.co/NicholasCorrado/tinyllama-1.1b-chat-v1.0-arena-hh-dpo) | TinyLlama-1.1B-Chat-v1.0 | 1.6 MB | 654 MB | 0.2% | 0.050 | 0.053 | 0.071 |
| [zzzekryo/Oprius-3.0-1.1B](https://huggingface.co/zzzekryo/Oprius-3.0-1.1B) | TinyLlama-1.1B-Chat-v1.0 | 7.9 MB | 656 MB | 1.2% | 0.048 | 0.045 | 0.755 |
| [wfajri/SmolLM2-FT-MyDataset-2026](https://huggingface.co/wfajri/SmolLM2-FT-MyDataset-2026) | SmolLM2-135M | 1.2 MB | 93.5 MB | 1.3% | 0.370 | 0.368 | 0.373 |
| [qgallouedec/my-other-awesome-model](https://huggingface.co/qgallouedec/my-other-awesome-model) | Qwen2.5-0.5B | 18.9 MB | 358 MB | 5.3% | 0.157 | 0.145 | 0.268 |
| [ambuj1/SmolLM2-135M-Instruct-pirate-frugl](https://huggingface.co/ambuj1/SmolLM2-135M-Instruct-pirate-frugl) | SmolLM2-135M-Instruct | 8.4 MB | 92.2 MB | 9.1% | 0.304 | 0.322 | 1.454 |
| [lgxz/SmolLM2-FT1](https://huggingface.co/lgxz/SmolLM2-FT1) | SmolLM2-135M | 14.9 MB | 94.8 MB | 16% | 0.285 | 0.207 | 0.564 |
| [kz919/QwQ-0.5B-Distilled-SFT](https://huggingface.co/kz919/QwQ-0.5B-Distilled-SFT) | Qwen2.5-0.5B-Instruct | 83.2 MB | 362 MB | 23% | 0.183 | 0.180 | 0.480 |
| [h4rz3rk4s3/TinyPoliticaLlama-1.1B](https://huggingface.co/h4rz3rk4s3/TinyPoliticaLlama-1.1B) | TinyLlama-1.1B-Chat-v1.0 | 372 MB | 654 MB | 57% | 0.032 | 0.033 | 0.630 |
| [MultiverseComputingCAI/LittleLamb](https://huggingface.co/MultiverseComputingCAI/LittleLamb) | Qwen3-0.6B | 206 MB | 222 MB | 93% | 0.127 | 0.127 | n/a |
| [ahmedheakl/qwen2.5_0.5b_llamafac_130k-stack](https://huggingface.co/ahmedheakl/qwen2.5_0.5b_llamafac_130k-stack) | Qwen2.5-Coder-0.5B-Instruct | 464 MB | 439 MB | 106% | 0.017 | 0.017 | 2.056 |

- **Delta:** the file `deltapack make` writes with its default settings (deltapack 0.7.0).
- **4-bit copy:** the same fine-tune as a base pack of its own, which is what you would
  download without deltapack. Tokenizer files are included on both sides.
- **KL:** how far the word probabilities are from the original fine-tune's; 0 is identical,
  lower is better. "Base alone" is the base pack without the delta.

## What it shows

- **Size:** the middle of the ten is 12% of a 4-bit copy. Seven are under 25%, five are
  under 10%, and one is larger than the copy. All ten together: 1.18 GB instead of 3.62 GB.
- **Quality:** nine are within about 8% of the 4-bit copy's KL, some better and some worse.
  One, SmolLM2-FT1, is clearly worse (0.285 against 0.207).
- SmolLM2-FT-MyDataset-2026 says little about quality: its base alone scores the same.

## Where deltapack does badly

- **qwen2.5_0.5b_llamafac_130k-stack (106%).** The base uses one table as both its input and
  its output layer. This fine-tune's file has that table twice, with identical contents, and
  deltapack 0.7.0 stores both. Kept once, the delta would be about 319 MB (73% of the copy).
  In a random 100 fine-tunes of the same kind of base, 6 had two such tables that matched
  in the three places we compared.
- **LittleLamb (93%).** A compressed version of its base, with layers of other sizes. There
  is nothing to take a difference from, so the delta holds the whole model.
- **SmolLM2-FT1 (KL 0.285 against 0.207).** Its weights moved by about 0.6%, less than the
  4-bit steps of the base pack. No setting we tried closes the gap below the size of a whole
  copy: `--method full` matches it at 90 MB, and `--target-size 40MB` was worse than the
  default (0.321).
- **Time.** `make` is slow when a big vocabulary changed. Compressing that one table for
  QwQ-0.5B-Distilled-SFT takes about 8 minutes on one core, estimated from a quarter of it.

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

The numbers are in [real-finetunes.json](real-finetunes.json). To measure another pair:

```bash
python scripts/eval_real.py BASE_REPO FINETUNE_REPO --work DIR --prompts ultrachat_test_gen.parquet
```
