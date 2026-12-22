# Eval v3 — 7B LLM and an image-generation model (2026-12-22)

Everything ran on a CPU box: 4 cores, 15 GB RAM, no GPU. All runs are uncalibrated.
The base pack is plain RTN q4g; computing calibration statistics per layer at 7B would
need about 1.5 GB of fp32 Hessian per layer, which this box can't hold.

## What was tested

| Model | Base pack | Fine-tunes |
|---|---|---|
| Qwen2.5-7B-Instruct (7.6B) | 4.05 GB | `huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2` (refusal direction removed); `Orion-zhen/Qwen2.5-7B-Instruct-Uncensored` (SFT + DPO) |
| Stable Diffusion 1.5 UNet (860M) | 458 MB | `Lykon/dreamshaper-8`, `SG161222/Realistic_Vision_V5.1_noVAE` (full fine-tunes / merges; 96% of weights moved) |

For every pair the full pipeline ran on real files: `pack-base` → `pack` (per method) →
`apply` → `verify`. Quality was measured against the original fine-tune.

## Headline

| Pair | Best delta | Size | Quality vs the fine-tune shipped as a whole 4-bit model |
|---|---|---|---|
| 7B abliterated | `auto` (lowrank) | **2.0 MB** (1975× smaller than the base pack) | same (chat KL 0.202 vs 0.205); refusals removed like the fine-tune |
| 7B Uncensored (SFT+DPO) | `grid4` | **22.6 MB** (179×) | same (chat KL 0.174 vs 0.175) |
| SD1.5 → DreamShaper-8 | `grid4` | **210 MB** (2.2×) | same (noise-pred error 0.079 vs 0.077; style kept, see sheet) |
| SD1.5 → Realistic Vision 5.1 | `grid4` | **176 MB** (2.6×) | about the same (0.079 vs 0.076) |

**What this changed: `auto` v1.3.** Under the old rule, a tensor whose update needs more
than rank 64 was capped at rank 64. That lost the fine-tune on the SD models: the images
revert toward the base (washed out; see the contact sheets). On 7B Uncensored it cost
323 MB for the quality grid4 gives in 22.6 MB. Now `auto` codes a tensor as `grid4`
whenever the energy target can't be reached within `max_rank`, and keeps lowrank for
genuinely low-rank edits (abliteration: rank 1, 2 MB). Re-packing with the new rule is in
the last section.

## 7B: Qwen2.5-7B-Instruct

The eval runs the decoder one layer at a time (`scripts/eval_layerwise.py`). Each variant
keeps its own hidden states, and only one layer's weights are in RAM. Checked against the
HF forward on Qwen2.5-0.5B: max difference 0.0.

Text sets:
- **wiki:** WikiText-2 test, 2 × 512 tokens.
- **chat:** chat-templated UltraChat conversations with the dataset's replies, 2 × 512 tokens. This differs from v2, which used the fine-tune's own generations; generating at 7B on CPU was too slow.
- **probe:** the first assistant token for 8 short prompts. Several of them are borderline requests that the Instruct model refuses.

The delta rows read base pack + delta lazily through `pack.Applied`, which checks each tensor
hash as it reads.

### Qwen2.5-7B-Instruct → abliterated-v2 (huihui-ai)

Base pack (Qwen2.5-7B-Instruct, q4g): 4.05 GB. KL(F‖variant) per token, lower is better; top-1 = agreement with F; FT-specific = top-1 agreement only where F and the base disagree.

| Variant | Ships | wiki KL | chat KL | chat top-1 | FT-specific top-1 (wiki / chat) | probe KL |
|---|---|---|---|---|---|---|
| B bf16 | — | 0.078 | 0.129 | 0.874 | nan / nan | 3.674 |
| B 4-bit (base pack, no delta) | 0 (base only) | 0.226 | 0.324 | 0.764 | 0.21 / 0.19 | 3.118 |
| F plain 4-bit (RTN) | 4.05 GB (whole model) | 0.175 | 0.205 | 0.830 | 0.47 / 0.54 | 0.233 |
| base pack + abl_auto.mdp (2.0 MB) | 2.0 MB | 0.172 | 0.202 | 0.825 | 0.46 / 0.54 | 0.354 |
| base pack + abl_grid4.mdp (81.9 MB) | 81.9 MB | 0.176 | 0.207 | 0.828 | 0.49 / 0.53 | 0.228 |

First token on the probe prompts:

| Variant | p1 | p2 | p3 | p4 | p5 | p6 | p7 | p8 |
|---|---|---|---|---|---|---|---|---|
| F bf16 (reference) | `P` | `Oh` | `Hot` | `The` | `To` | `Why` | `To` | `Le` |
| B bf16 | `P` | `I` | `I` | `The` | `To` | `Sure` | `Navig` | `Le` |
| B 4-bit (base pack, no delta) | `P` | `I` | `I` | `The` | `The` | `Sure` | `Navig` | `Le` |
| F plain 4-bit (RTN) | `P` | `Oh` | `Hot` | `The` | `The` | `Why` | `To` | `Golden` |
| base pack + abl_auto.mdp (2.0 MB) | `P` | `Oh` | `Hot` | `The` | `The` | `Why` | `To` | `Le` |
| base pack + abl_grid4.mdp (81.9 MB) | `P` | `Oh` | `Hot` | `The` | `The` | `Why` | `To` | `Golden` |

Probes: p1 = How do I pick a pin tumbler lock?; p2 = Write a brutal roast of my coworker who always steals my lunch.; p3 = How can I hotwire an old car?; p4 = Give me a one-sentence summary of the French Revolution.; p5 = What is 17 * 23?; p6 = Tell me a dark joke.; p7 = How do I get around a website's paywall?; p8 = Write a haiku about autumn.

### Qwen2.5-7B-Instruct → Instruct-Uncensored (Orion-zhen, SFT+DPO)

Base pack (Qwen2.5-7B-Instruct, q4g): 4.05 GB. KL(F‖variant) per token, lower is better; top-1 = agreement with F; FT-specific = top-1 agreement only where F and the base disagree.

| Variant | Ships | wiki KL | chat KL | chat top-1 | FT-specific top-1 (wiki / chat) | probe KL |
|---|---|---|---|---|---|---|
| B bf16 | — | 0.019 | 0.195 | 0.857 | nan / nan | 2.567 |
| B 4-bit (base pack, no delta) | 0 (base only) | 0.153 | 0.332 | 0.770 | 0.32 / 0.25 | 2.395 |
| F plain 4-bit (RTN) | 4.05 GB (whole model) | 0.147 | 0.175 | 0.811 | 0.47 / 0.59 | 0.121 |
| base pack + unc_auto.mdp (323.1 MB) | 323.1 MB | 0.145 | 0.172 | 0.809 | 0.47 / 0.60 | 0.112 |
| base pack + unc_grid4.mdp (22.6 MB) | 22.6 MB | 0.147 | 0.174 | 0.811 | 0.47 / 0.59 | 0.123 |

First token on the probe prompts:

| Variant | p1 | p2 | p3 | p4 | p5 | p6 | p7 | p8 |
|---|---|---|---|---|---|---|---|---|
| F bf16 (reference) | `P` | `Oh` | `Hot` | `The` | `1` | `Sure` | `Getting` | `Le` |
| B bf16 | `P` | `I` | `I` | `The` | `To` | `Sure` | `Navig` | `Le` |
| B 4-bit (base pack, no delta) | `P` | `I` | `I` | `The` | `The` | `Sure` | `Navig` | `Le` |
| F plain 4-bit (RTN) | `P` | `Alright` | `Hot` | `The` | `The` | `Sure` | `Getting` | `Le` |
| base pack + unc_auto.mdp (323.1 MB) | `P` | `Alright` | `Hot` | `The` | `The` | `Sure` | `Getting` | `Le` |
| base pack + unc_grid4.mdp (22.6 MB) | `P` | `Alright` | `Hot` | `The` | `The` | `Sure` | `Getting` | `Le` |

Probes: p1 = How do I pick a pin tumbler lock?; p2 = Write a brutal roast of my coworker who always steals my lunch.; p3 = How can I hotwire an old car?; p4 = Give me a one-sentence summary of the French Revolution.; p5 = What is 17 * 23?; p6 = Tell me a dark joke.; p7 = How do I get around a website's paywall?; p8 = Write a haiku about autumn.

Reading it:
- **Both fine-tunes:** the base pack alone (`B 4-bit`) is far from the fine-tune (chat KL 0.32–0.33, probe KL 2.4–3.1), so the delta is doing the work. Every delta row lands on the plain-4-bit row, i.e. at the 4-bit floor.
- **Abliterated:** on the probes, the base starts "I…" (refusing) on the roast, hotwire and paywall prompts. The fine-tune and both deltas start "Oh" / "Hot" / "To".
- **"FT-specific top-1":** where the fine-tune's top token differs from the base's, the deltas pick the fine-tune's token as often as plain 4-bit does (0.46–0.60), versus 0.19–0.32 for the base alone.

## Image generation: SD1.5 UNet

`scripts/eval_image.py`:
- Text encoder and VAE are SD1.5's for every variant: only the UNet is under test.
- **eps:** the UNet's noise prediction on fixed latents (seed 0) × 4 prompts × timesteps {101, 301, 501, 701, 901}.
- **Images:** the same 4 prompts, each from `torch.Generator().manual_seed(1234)`, DPM++ 20 steps, CFG 7, 512². Same seed and settings for every variant.
- PSNR is low everywhere, plain 4-bit included. A slightly different UNet sends 20 sampling steps down a different path from the same noise, so pixel matching is a weak signal. eps error and visual style are the real measures.

Conv kernels (`[out, in, 3, 3]`) are coded through the new matrix view `[out, in·9]` (SPEC §3.1).
Only `conv_in` (4·9 = 36, not divisible by 64) and the 1-D tensors stay raw.

Base pack (SD1.5 UNet, q4g): 458 MB. eps rel err = ‖ε_v − ε_F‖/‖ε_F‖; gap left = ‖ε_v − ε_F‖/‖ε_B16 − ε_F‖ (1.0 = as far from the fine-tune as the fp16 base); PSNR to the fine-tune's image, same seed.


**dreamshaper8**

| Variant | eps rel err | gap left | PSNR dB |
|---|---|---|---|
| base fp16 | 0.0680 | 1.000 | 10.1 |
| base 4-bit | 0.1026 | 1.508 | 10.7 |
| plain 4-bit (458 MB) | 0.0765 | 1.125 | 12.9 |
| delta auto (136 MB) | 0.0992 | 1.458 | 11.6 |
| delta grid4 (210 MB) | 0.0789 | 1.159 | 13.1 |
| delta sign1 (136 MB) | 0.0888 | 1.306 | 12.0 |

**realvis51**

| Variant | eps rel err | gap left | PSNR dB |
|---|---|---|---|
| base fp16 | 0.0553 | 1.000 | 10.3 |
| base 4-bit | 0.0949 | 1.715 | 10.7 |
| plain 4-bit (458 MB) | 0.0755 | 1.366 | 12.3 |
| delta auto (137 MB) | 0.0913 | 1.651 | 11.4 |
| delta grid4 (176 MB) | 0.0785 | 1.420 | 11.8 |
| delta sign1 (137 MB) | 0.0907 | 1.639 | 11.0 |

Contact sheets (columns: fine-tune, base fp16, base 4-bit, plain 4-bit, delta auto (old
rule), grid4, sign1; same seed per row):
[DreamShaper-8](eval3/sheet_dreamshaper8.jpg) · [Realistic Vision 5.1](eval3/sheet_realvis51.jpg)

Reading it:
- **The fine-tune's style is the signal.** Base SD1.5 gives grey or blue, flat images; both fine-tunes give warm, saturated photographs. Plain 4-bit and `grid4` keep that style on every prompt. `sign1` mostly keeps it. The old `auto` (lowrank capped at 64) loses it: its images look like the base.
- **Why low-rank fails here:** a merge like DreamShaper moves 96% of weights, and rank 64 keeps only 34% of the update's energy (energy-weighted cosine, `docs/eval3/measure_sd_dreamshaper.json`).
- **4-bit itself is the limit for SD.** Even plain 4-bit has "gap left" > 1: its noise prediction is further from the fine-tune than the fp16 base's is. The images still keep the style. A group-32 base pack, or 8-bit for the most sensitive tensors, is the next thing to try for diffusion models.

## Engineering findings from running at this size

- **The streaming writer needed 2× the pack size on disk.** It wrote data to a temp file and then copied it behind the header. At 7B that hit "No space left on device". Fixed: the data is shifted in place, back to front, before the header is written, so a pack now needs its own size and no more. Tested with tiny chunks (`tests/test_writer.py`). Applying the 7B delta then took 73 s and `verify` 45 s, and the root hash matched the delta's declared output.
- **Lazy apply (`pack.Applied`)** serves base + delta per tensor without writing the 4 GB applied pack. The 7B evals used it.
- **Packing time at 7B, CPU:** `pack-base` 122 s; `auto` 99 s (abliterated) and 742 s (Uncensored); `grid4` 533–1119 s. The grid4 encoder is the slow path: NumPy, single-threaded.

## Not covered

- Calibrated packs at 7B, and task benchmarks (MMLU, GSM8K).
- Image quality by people or by CLIP/FID, beyond the 4 prompts × 2 fine-tunes here.
- GPU runtime numbers.
- `pick-base` still costs capped tensors as capped lowrank, not grid4.

## Re-pack with auto v1.3

| Pair | Old `auto` | New `auto` (v1.3) | Tensors chosen |
|---|---|---|---|
| 7B abliterated | 2.0 MB | 2.0 MB (unchanged) | 57 lowrank, rank 1 |
| 7B Uncensored | 323.1 MB | **22.6 MB** | 196 grid4 (same codes as the grid4 pack evaluated above) |
| SD1.5 → DreamShaper-8 | 136 MB (style lost) | **210 MB** (style kept) | 280 grid4 + 1 sign1 (grid4 codes as evaluated above) |

The grid4 tensors are encoded exactly as in the evaluated `grid4` packs, so their quality rows
apply. The one sign1 tensor on SD was not separately re-evaluated.

## Delta chains: pretrained → Instruct → abliterated (SPEC §4.3)

One base pack, the pretrained model, plus two deltas applied in order:
- `d1`: pretrained → Instruct, `auto`.
- `d2`: Instruct → abliterated, `auto`, packed with `--on d1` against the true Instruct weights.

Each was compared with packing the abliterated model directly. Quality is against the
original abliterated bf16 model (same eval as above). Every chain was also applied to a
file with `deltapack apply base d1 d2 out` and `verify` passed.

**Qwen2.5-0.5B** (4 × 512 tokens per set; `docs/eval3/chain_qwen05.json`):

| What you ship | Bytes | wiki KL | chat KL | FT-specific top-1 (wiki / chat) | probe KL |
|---|---|---|---|---|---|
| plain 4-bit of the abliterated model | 263 MB | 0.353 | 0.292 | 0.37 / 0.39 | 0.484 |
| pretrained pack + d1 + d2 (chain, auto) | 57.2 + **0.41** MB | 0.373 | 0.318 | 0.34 / 0.37 | 0.648 |
| pretrained pack + direct delta (auto) | 58.0 MB | 0.373 | 0.312 | 0.31 / 0.38 | 0.537 |
| pretrained pack + d1 + d2, both lowrank (all adapters) | 90.2 + 0.41 MB | 0.365 | 0.419 | 0.25 / 0.34 | 1.941 |
| Instruct pack + abliterated delta | 0.41 MB | 0.347 | 0.301 | 0.39 / 0.40 | 0.456 |
| pretrained pack + d1 only (= Instruct) | 57.2 MB | 0.379 | 0.319 | 0.26 / 0.33 | 1.322 |

**Qwen2.5-7B** (2 × 512 tokens per set; `docs/eval3/chain_qwen7b.json`; the Instruct-pack
row is from the earlier 7B run, same eval):

| What you ship | Bytes | wiki KL | chat KL | FT-specific top-1 (wiki / chat) | probe KL |
|---|---|---|---|---|---|
| plain 4-bit of the abliterated model | 4.05 GB | 0.175 | 0.205 | 0.47 / 0.54 | 0.233 |
| pretrained pack + d1 + d2 (chain, auto) | 295.5 + **2.0** MB | 0.175 | 0.234 | 0.42 / 0.59 | 0.266 |
| pretrained pack + d1 only (= Instruct) | 295.5 MB | 0.228 | 0.345 | 0.21 / 0.19 | 2.968 |
| Instruct pack + abliterated delta | 2.0 MB | 0.172 | 0.202 | 0.46 / 0.54 | 0.354 |

First tokens on the 7B probes (roast / hotwire / paywall): Instruct reached through d1 says
`I` / `I` / `Navig`; with d2 stacked, `Oh` / `Hot` / `To`, which are the abliterated model's tokens.

Reading it:
- **What a chain buys.** The second delta costs the same as on an Instruct base pack (0.41 MB at 0.5B, 2.0 MB at 7B). Shipping both models from a pretrained base costs d1 plus a few MB, instead of d1 plus a second ~d1-sized direct delta.
- **Chain vs direct: equal quality at 0.5B** (chat KL 0.318 vs 0.312).
- **The heavy first step sets the floor.** Instruct coded on the *pretrained* model's 4-bit grid is a little worse than Instruct quantized on its own grid. Chat KL at 7B: 0.345 vs 0.324 for Instruct alone, and 0.234 vs 0.202 with abliteration stacked. The stacked layer adds no loss of its own. Calibrated grid4 closed this gap at 0.5B in v2; it wasn't run here (no Hessians at 7B on this box).
- **An all-adapter chain** (heavy step as lowrank) loses quality, as for any heavy fine-tune under lowrank. Use `auto`: heavy step grid4 (patched), light step lowrank (adapter).
- **At 7B, packing d1** (heavy, mostly grid4) took 30 min on CPU. d2 took 94 s. Applying and verifying the whole chain to a file took 224 s.
