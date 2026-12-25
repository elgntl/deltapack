# auto-v3: the fine-tune shows where precision counts (2026-12-25)

`deltapack make ... --method auto-v3` is for fine-tunes that changed a lot. It runs the fine-tune,
measures how much each layer, row and column matters for its answers, and spends the bytes there.
New in 0.11. The definitions are in [SPEC §12](../SPEC.md#12-finer-layers-and-auto-v3-011).

## Results

KL says how far the word probabilities are from the original fine-tune's: 0 is identical, lower is
better. All rows of a model are measured on the same 36 texts, which the encoder never sees.

| Fine-tune | Base | Base alone | 4-bit copy | `auto` | `auto-v3` |
|---|---|---|---|---|---|
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | SmolLM2-135M | 0.899 | 93.4 MB, 0.208 | 46.4 MB, 0.221 | **31.3 MB, 0.041** |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Qwen2.5-0.5B | 0.331 | 357.7 MB, 0.120 | 178.9 MB, 0.121 | **88.8 MB, 0.033** |
| [QwQ-0.5B-Distilled-SFT](https://huggingface.co/kz919/QwQ-0.5B-Distilled-SFT) | Qwen2.5-0.5B-Instruct | 0.533 | 362.0 MB, 0.202 | 85.2 MB, 0.210 | **62.8 MB, 0.060** |
| [SmolLM2-FT1](https://huggingface.co/lgxz/SmolLM2-FT1) | SmolLM2-135M | 1.016 | 94.8 MB, 0.288 | 16.0 MB, 0.274 | **16.0 MB, 0.049** |

- The rules were chosen on the first model only. Qwen2.5-0.5B-Instruct led to one change, for speed:
  one step leaves very wide layers out, which made its delta slightly worse (88.8 MB instead of 87.5,
  KL 0.033 instead of 0.032). The last two were measured once, at the end. They are from our
  [ten random fine-tunes](real-finetunes.md), picked here because they changed a lot.
- The deltas are 0% to 50% smaller, and 3.5 to 5.5 times closer to the fine-tune than `auto`'s. They
  are that much closer than a 4-bit copy of the fine-tune, too.
- **Where it brings nothing:** changes that fit a small low-rank update, as LoRA and abliteration
  make them. `auto-v3` stores those exactly as `auto` does: Qwen2.5-0.5B-Instruct-abliterated-v3
  takes 411.6 KB with it and 411.5 KB with `auto`. It then doesn't even start PyTorch.

With a limit, for SmolLM2-135M-Instruct:

| Option | Delta | KL |
|---|---|---|
| `--target-size 20MB` | 19.6 MB | 0.111 |
| `--max-kl 0.1` | 21.3 MB | 0.098 |
| none | 31.3 MB | 0.041 |

## What it costs

| On 4 CPU cores | `auto` | `auto-v3` |
|---|---|---|
| Make SmolLM2-135M-Instruct | 13 s, 0.8 GB of memory | 2 min 5 s, 6.7 GB |
| Make Qwen2.5-0.5B-Instruct | 42 s, 2.5 GB | 5 min 38 s, 8.7 GB |
| Make QwQ-0.5B-Distilled-SFT | 1 min 26 s, 2.7 GB | 6 min 19 s, 8.7 GB |
| Rebuild SmolLM2-135M-Instruct with `get` | 1.8 s | 1.4 s |

- It needs `deltapack[torch]`, memory for the whole model, and a text model that Transformers can
  run. If one of these is missing it says so, and `--method auto` still works.
- Whoever opens the delta needs none of that, only deltapack 0.11 or later.
- The changed layers become 8-bit. The delta is smaller, but a base pack that a delta was applied
  to, or a GGUF file made from it, is larger than with `auto`: 145 MB for SmolLM2-135M-Instruct.
- The measurement differs slightly between computers. So the file does, too, unlike with the other
  methods.

## How we got there

We wrote down several rules for dividing the bytes, and let them compete on SmolLM2-135M-Instruct.
Each rule chose for each layer among the 4-bit codes of `auto` and finer ones, until the same
number of bytes was spent. `auto` itself takes 46.1 MB there (without the model's other files), at
a KL of 0.221.

| Rule: what the next byte goes to | KL at 39.2 MB | 46.1 MB | 51.7 MB | 57.7 MB |
|---|---|---|---|---|
| 1. the largest error in the weights (as `auto-v2`) | 0.151 | 0.135 | 0.049 | 0.032 |
| 2. … relative to the layer's weights | 0.143 | 0.139 | 0.135 | 0.130 |
| 3. … relative to the layer's change | 0.147 | 0.136 | 0.132 | 0.130 |
| 4. the largest error in the layer's output (as `--calib`) | 0.162 | 0.152 | 0.150 | 0.130 |
| 5. … relative to the output | 0.163 | 0.137 | 0.134 | 0.130 |
| 6. error × how much the layer matters for the answers | 0.161 | 0.087 | 0.038 | 0.020 |
| 7. … each row and column | 0.149 | 0.065 | 0.036 | 0.019 |
| 8. … each single weight | 0.131 | 0.065 | 0.036 | 0.019 |
| 9. the measured effect of the very error | 0.124 | 0.053 | 0.031 | 0.018 |

How much a layer matters for the answers is what counts. Sizes and errors of the weights alone say
little about it. Rows and columns (7) tell nearly as much as every single weight (8), with
far less to store.

The larger step came from using the measurement for every weight, not only for every layer: one
price for a bit, everywhere. Each code is then the one with the least *importance · error² + price ·
bits*. This took the delta to 30 MB at a KL of about 0.065. Two refinements brought that to about
0.045:

- The fine-tune's whole change has to arrive. The cheapest code is "no change", so a plain
  formula loses part of every change.
- Errors of one column are taken back in the next ones.

The texts to measure on are written by the fine-tune itself. That worked as well as texts we chose, and
needs no data from the user.

**A middle step.** One suggestion was to keep values close to the middle between two codes there
(0.51 to 0.53 become 0.50, and so on), and to round all others as usual. It improves on 4-bit codes, and
with the packing of `auto` it beats using finer codes for some layers and not for others. With the
better packing of `auto-v3` it no longer does. The formula above does the same thing in general: it
decides for each weight if the finer step is worth its bits.
