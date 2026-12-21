# Results v2: calibrated methods, chat-format eval (2026-12-21)

Qwen2.5-0.5B family on CPU, `scripts/eval_pairs.py` (v2). Raw data:
`docs/eval2/*.json`. Earlier, uncalibrated WikiText-only results:
[eval-results-v1.md](eval-results-v1.md).

**How quality is measured.** Against the original bf16 fine-tune, KL divergence
of next-token distributions (lower is better) on two texts:
- **Wiki**: 4,096 tokens of held-out WikiText-2.
- **Chat**: the fine-tune's own greedy answers to 12 held-out UltraChat
  prompts, scored on the answer tokens only. This is where instruction
  fine-tunes differ from their base. Calibration uses UltraChat rows 0–2,000;
  eval prompts come from rows 20,000+, so nothing is shared.

**Reference rows.** *F-4bit RTN / GPTQ*: the fine-tune quantized on its own
(what people ship today, 262.7 MB; GPTQ is the strong baseline). *B-4bit*: the
calibrated base alone. *ideal*: calibrated base + the exact fp32 update. All
delta rows sit on the same calibrated (GPTQ) base pack. `+cal` = calibrated
encoder, `+absorb` = LoftQ-style fit of the base's 4-bit error.

### Abliterated (rank-1 edit of 46 tensors), base = Instruct

| Variant | Download | vs 4-bit | Wiki KL ↓ | Chat KL ↓ | Chat top-1 |
|---|---|---|---|---|---|
| F-4bit RTN | 262.66 MB | 1× | 0.345 | 0.268 | 0.744 |
| F-4bit GPTQ | 262.66 MB | 1.0× | 0.243 | 0.159 | 0.799 |
| B-4bit GPTQ (no delta) | 0 | — | 0.255 | 0.171 | 0.804 |
| ideal (base + exact delta) | — | — | 0.242 | 0.157 | 0.816 |
| lowrank | 0.41 MB | 641.0× | 0.242 | 0.157 | 0.816 |
| lowrank +cal | 0.41 MB | 640.9× | 0.242 | 0.157 | 0.816 |
| lowrank +cal +absorb | 0.41 MB | 640.9× | 0.235 | 0.158 | 0.810 |
| sign1 1.3b | 17.67 MB | 14.9× | 0.245 | 0.159 | 0.807 |
| sign1 1.0b +cal | 15.00 MB | 17.5× | 0.244 | 0.162 | 0.806 |
| sign1 1.3b +cal | 17.65 MB | 14.9× | 0.243 | 0.159 | 0.808 |
| grid4 | 15.17 MB | 17.3× | 0.294 | 0.198 | 0.789 |
| grid4 +cal | 15.15 MB | 17.3× | 0.253 | 0.154 | 0.814 |
| auto +cal +absorb | 0.41 MB | 640.9× | 0.235 | 0.158 | 0.810 |

### Merged LoRA (sakthai-context-merged-v4), base = Instruct

| Variant | Download | vs 4-bit | Wiki KL ↓ | Chat KL ↓ | Chat top-1 |
|---|---|---|---|---|---|
| F-4bit RTN | 262.66 MB | 1× | 0.551 | 0.389 | 0.758 |
| F-4bit GPTQ | 262.66 MB | 1.0× | 0.402 | 0.220 | 0.818 |
| B-4bit GPTQ (no delta) | 0 | — | 0.736 | 1.079 | 0.638 |
| ideal (base + exact delta) | — | — | 0.331 | 0.283 | 0.797 |
| grid4 | 49.60 MB | 5.3× | 0.599 | 0.377 | 0.774 |
| grid4 +cal | 54.26 MB | 4.8× | 0.344 | 0.212 | 0.826 |
| lowrank | 17.66 MB | 14.9× | 0.331 | 0.283 | 0.796 |
| lowrank +cal | 15.87 MB | 16.6× | 0.331 | 0.290 | 0.788 |
| lowrank +cal +absorb | 15.87 MB | 16.6× | 0.290 | 0.238 | 0.813 |
| sign1 1.3b | 56.20 MB | 4.7× | 0.410 | 0.406 | 0.745 |
| sign1 1.0b +cal | 45.50 MB | 5.8× | 0.446 | 0.424 | 0.747 |
| sign1 1.3b +cal | 55.79 MB | 4.7× | 0.366 | 0.363 | 0.766 |
| auto +cal +absorb | 15.87 MB | 16.6× | 0.290 | 0.238 | 0.813 |

### Heavy full fine-tune (pretrained → Instruct), base = pretrained

| Variant | Download | vs 4-bit | Wiki KL ↓ | Chat KL ↓ | Chat top-1 |
|---|---|---|---|---|---|
| F-4bit RTN | 262.66 MB | 1× | 0.337 | 0.267 | 0.760 |
| F-4bit GPTQ | 262.66 MB | 1.0× | 0.240 | 0.168 | 0.818 |
| B-4bit GPTQ (no delta) | 0 | — | 0.286 | 0.269 | 0.760 |
| ideal (base + exact delta) | — | — | 0.250 | 0.167 | 0.789 |
| grid4 | 68.77 MB | 3.8× | 0.354 | 0.281 | 0.742 |
| grid4 +cal | 72.78 MB | 3.6× | 0.268 | 0.166 | 0.798 |
| lowrank | 90.22 MB | 2.9× | 0.304 | 0.238 | 0.765 |
| lowrank +cal | 89.91 MB | 2.9× | 0.293 | 0.223 | 0.772 |
| lowrank +cal +absorb | 89.91 MB | 2.9× | 0.226 | 0.163 | 0.797 |
| sign1 1.3b | 78.11 MB | 3.4× | 0.387 | 0.214 | 0.766 |
| sign1 1.0b +cal | 62.98 MB | 4.2× | 0.363 | 0.213 | 0.777 |
| sign1 1.3b +cal | 78.09 MB | 3.4× | 0.349 | 0.199 | 0.782 |
| auto +cal +absorb | 89.91 MB | 2.9× | 0.226 | 0.163 | 0.797 |
Notes: the merged-LoRA model answers briefly (632 chat tokens), so its chat
column is the noisiest. `grid4` rows ship unchanged tensors as `same`.

## Base picker (final `auto` rule)

| Candidate base | All other models as deltas |
|---|---|
| **Instruct** (recommended) | **104.6 MB** |
| abliterated | 105.0 MB |
| sakthai | 122.0 MB |
| pretrained | 260.6 MB |

## Runtime prototype (CPU, `scripts/runtime_demo.py`, `docs/eval2/runtime_demo.json`)

| | |
|---|---|
| 4-bit base | 247 MB |
| adapters resident at once | abliterated 0.35 MB + sakthai 15.75 MB |
| adapter switch | per request (routing); mixed batches verified exact in tests |
| patch swap: serving pause | 44–97 ms (46–168 tensors) |
| patch swap: staging (off the serving path) | 3–10 s (CPU NumPy decode) |
| rollback pause | 109 ms |

## End-to-end CLI on real models

Calibrated base → `pack --method auto --calib --absorb --gate-kl` → `sign` →
`verify --pubkey` → `apply` → `check` (fingerprint) → `export-lora`:
all pass. The gate refused a delta at `--gate-kl 0.01` (KL 0.30) without
writing it. The fingerprint matched the delivered model 100% and flagged the
plain base against the same delta (top-1 0.66 → MISMATCH).

## Conclusions

1. **`auto` (calibrated lowrank + absorb) is the best method on all three
   pairs**: 641× smaller than the 4-bit fine-tune for the abliteration edit,
   16.6× for the merged LoRA, 2.9× for the heavy full fine-tune. On Wiki it
   beats even the GPTQ-quantized fine-tune on every pair. On chat it beats
   GPTQ on the heavy fine-tune (0.163 vs 0.168), ties on abliterated
   (0.158 vs 0.159), and trails on the merged LoRA (0.238 vs 0.220).
2. **Calibration is the biggest single lever.** GPTQ cuts the 4-bit loss by
   ~30–40% for every model; calibrated `grid4` becomes competitive with GPTQ
   (best chat KL on the merged LoRA, 0.212, at 4.8×); `+absorb` lets a small
   adapter also cancel part of the base's rounding error.
3. **`sign1` (1.0 / 1.3 bit) is dominated.** Calibration helps it (heavy pair
   chat 0.214 → 0.199), but calibrated lowrank is better at similar size on
   every pair. It stays available; `auto` no longer picks it unless lowrank
   would be > 8× larger. Choosing per tensor by size, or by per-layer output
   error, both lost quality end-to-end. This rule rests on 3 pairs of one family.
4. **Entropy coding is nearly exhausted.** lzma is 8.4% smaller than zlib; the
   order-0 bound is 12%; context modeling adds < 1%. Not worth a custom coder.
5. **The base picker's choice holds**: Instruct as the base makes the
   collection 2.5× smaller than the pretrained model.
6. **Not yet measured**: 7B models, GPU runtimes with real 4-bit kernels,
   task benchmarks (MMLU, GSM8K, HumanEval), refusal behaviour of the
   abliterated model.
