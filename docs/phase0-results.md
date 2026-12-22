# Phase 0 results — Qwen2.5-0.5B family (2026-12-21)

`deltapack measure`, group size 64, rank-16 SVD energy on all 2-D layer weights.
4-bit model = 262 MB of quantizable weights (q4g). Sizes use zlib, not yet a
context entropy coder.

| Pair | Kind of fine-tune | Delta vs 4-bit | Codes changed | Update kept (cosine), grid4 | Rank-16 energy of update |
|---|---|---|---|---|---|
| Qwen2.5-0.5B → Instruct | full fine-tune, heavy | 61 MB, **4.3× smaller** (23%) | 18.6% | 0.53 | 0.09 (not low-rank) |
| Instruct → sakthai-context-merged-v4 | merged LoRA | 39 MB, **6.8×** (15%) | 10.6% | 0.46 | **0.999** |
| Instruct → abliterated-v3 | rank-1 edit of 46 tensors (o_proj, down_proj) | 6.6 MB, **40×** (2.5%) | 1.4% | 0.38 | **0.998** (changed tensors) |

## What this says

1. **G0 passes**: two of three real pairs are under 20% of the 4-bit model.
2. **Small-update erasure is real on real models.** On the shared grid only
   38–53% of the update direction survives — the same as plain 4-bit of the
   fine-tune would give (synthetic check), but too low to trust without evals.
3. **Most real fine-tunes are low-rank.** For both low-rank pairs, a `lowrank`
   kind (fp16 U·V on top of the 4-bit base, i.e. adapter mode) keeps ~100% of
   the update and is smaller than grid4:
   - merged LoRA at rank 16 ≈ 17.6 MB fp16 (vs 39 MB grid4)
   - abliteration at rank 1–2 on 46 tensors ≈ 0.3–0.6 MB (vs 6.6 MB)
4. The heavy full fine-tune (base → Instruct) is the honest worst case:
   4.3×, and 31% of its delta is the embedding table.

## Changed priorities

- Build the `lowrank` kind (auto rank by energy threshold) and adapter-mode
  apply/export **before** calibrated rounding.
- grid4 stays for full fine-tunes; calibration (Phase 2) decides whether it
  keeps quality.
- Next gate needs real evals (perplexity on held-out text), not weight metrics.
