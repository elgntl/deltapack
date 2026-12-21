# Model Delta — Specification v1

Status: draft v1.1 (2026-12-21): adds §3.4 delta methods, §3.5 base picker. Supersedes the v0 concept note.

## 1. What it is

A distribution and serving format for **collections of fine-tunes of one base model**.

```
base pack (.mbp, once)  +  delta pack (.mdp, per fine-tune)  →  fine-tune
```

It is a *collection* format. For a single model it loses slightly to plain 4-bit
(≈0.9×). It wins from two fine-tunes up. Every published number states this.

What it is not: a way to beat ~4× on one dense model; a generator; DRM; a
compressor for API-only models.

## 2. Key decisions (changed from v0)

| # | Decision | Why |
|---|---|---|
| D1 | Deltas are defined against the **dequantized 4-bit base pack**, not the fp16 base. Each delta pins one exact base pack by its root hash. | Reconstruction targets what the user actually has on disk. |
| D2 | **Shared-grid patch deltas**: the fine-tune is quantized *on the base's grid* (same group scales); the delta is the integer code difference `ΔQ = codes(F) − codes(B)`. | Mostly zeros → compresses well; apply is an exact integer add; result is a normal 4-bit model (1× VRAM, no re-quantization); output bytes are identical on every machine. |
| D3 | The delta never stores the base's quantization error `B − deq(Q(B))`. | That term is dense, ~one rounding step, often larger than a LoRA update. Storing it would collapse compression. |
| D4 | Groups where the fine-tune leaves the base grid's range use an **escape**: new scale + full codes for that group. | Correctness without giving up the common case. |
| D5 | **Adapter deltas** (low-rank `A, B`) are re-fit against `deq(Q(B))` (LoftQ-style): minimize `‖(F − deq(Q(B)) − A·B)·X‖`. | Fixes the QLoRA base-mismatch drift; zero runtime cost. |
| D6 | Integrity = **exact hashes of stored bytes** (per tensor + root). Behaviour fingerprint = **top-k token IDs** on fixed prompts, compared with tolerance, never a hash of logits. | Logits are not bit-reproducible across GPUs/kernels; stored bytes are. |
| D7 | "Bit-exact" means **deterministic decode** (same output bytes everywhere). Only `raw` is lossless w.r.t. the original fine-tune. | Lossy modes cannot round-trip exactly. |
| D8 | Container = **safetensors-compatible layout** with JSON metadata; no pickle. | mmap, zero-copy, existing tooling. |
| D9 | **No delta chains** in v1: a delta always targets a base pack. | No error accumulation; trivial lookup. |
| D10 | Sparse indices are coded as a **bitmask** (1 bit/weight) + values, then entropy-coded; never raw int32 indices. | int32 indices only beat dense fp16 below ~40% density. |

## 3. Numeric definitions (normative)

All decode math is integer or a single IEEE rounding. The NumPy reference
decoder in `modeldelta/` is the source of truth; faster decoders must match it
byte for byte.

### 3.1 Base quantization (`q4g`)

For a 2-D float tensor `W` of shape `[out, in]`, group size `G` (default 64)
along `in` (`in % G == 0`; otherwise the tensor is stored `raw`):

```
amax  = max |W[group]|                      (computed in fp32)
s     = fp16( amax / 7 )                    (s == 0 → s = 1, all codes 0)
q     = clip( round_half_even( fp32(W) / fp32(s) ), -8, 7 )   int8 storage
deq   = fp16( fp32(q) * fp32(s) )           single multiply, single rounding
```

Non-2-D tensors, non-float tensors and tensors whose `in` is not divisible by
`G` are stored `raw` in their original dtype.

### 3.2 Shared-grid delta (`grid4`)

Given base codes `qB`, scales `s`, and fine-tune `F`:

```
qF_raw = round_half_even( fp32(F) / fp32(s) )
in-range group  (all qF_raw in [-8, 7]):   ΔQ = qF_raw − qB         (int8, in [-15, 15])
escape group    (any outside):             new scale s' per 3.1 on F's group,
                                           new codes q' stored whole for that group
```

Apply: `q = qB + ΔQ` (in-range groups), `q = q', s = s'` (escape groups).
Result is again a `q4g` tensor.

Rounding mode is round-to-nearest in v1. Calibrated rounding (GPTQ-style error
feedback on the shared grid, §5) is a Phase 2 encoder option; it changes only
the encoder, never the decoder.

### 3.3 Payload coding

Per tensor: `mask` = packed bitmask of nonzero `ΔQ`; `vals` = nonzero `ΔQ` as
int8; `esc` = escape group indices (int32), scales (fp16), codes (int8).
Each stream is compressed with zlib level 9 in v1. A context-model entropy
coder (contexts: base code, group, previous delta, zero run) replaces zlib in a
later version; the stream boundaries stay the same.

Other tensor kinds: `raw` (original dtype bytes, used for norms, new tokens,
shape mismatches); `same` (identical to base, no payload); `lowrank` and
`sign1` (§3.4).

### 3.4 Delta methods (user-selectable, `--method`)

| Method | Result | Stored per tensor | Size | Serving |
|---|---|---|---|---|
| `grid4` | plain `q4g` tensor | ΔQ codes + escapes (§3.2) | data-dependent | patch mode, zero runtime cost |
| `lowrank` | `q4g+lowrank` | `U` fp16 `[out, r]`, `V` fp16 `[r, in]` | `2r(out+in)` bytes | adapter: `y = deq(W)x + U(Vx)` |
| `sign1` | `q4g+sign1` | sign bits, fp16 scale per row, optional exact outliers | ~1 bit/weight; ~1.3 with 1% outliers | adapter: `y = deq(W)x + Δ̂x` |
| `auto` | per tensor | `lowrank` if rank ≤ `max_rank` reaches the `energy` target and is smaller than `sign1`, else `sign1` | | |

`lowrank`, `sign1` and `auto` encode the **true** update `Δ = F − B` and need
the original base weights at pack time (`--base-weights`); the base's own
quantization error is never shipped (D3). Tensors bit-identical to the base are
shipped as `same` (no payload).

**lowrank**: rank `r` = smallest rank whose singular values hold `energy`
(default 0.99) of `‖Δ‖²`, capped at `max_rank` (default 64); randomized SVD
(encoder only). `U = U_r·√σ`, `V = √σ·V_rᵀ`. Decode: `Δ̂ = fp32(U) @ fp32(V)`.

**sign1**: the `k = round(outliers·n)` largest `|Δ|` (default `outliers =
0.01`) are stored exactly (fp16; flat indices as uint32 gaps, zlib). For the
rest, `Δ̂ᵢⱼ = αᵢ·(+1 if Δᵢⱼ ≥ 0 else −1)` with `αᵢ = mean |Δᵢⱼ|` over the row's
non-outliers (the L2-optimal scale). Decode is elementwise and exact.

**Materialization** (export, eval): `fp16( fp32(deq(qB, sB)) + Δ̂ )`. For
`sign1` this is bit-deterministic; for `lowrank` it depends on matmul rounding,
like any model. Integrity hashes cover stored bytes only (D6), never products.

Unmerged results must not be re-quantized into 4-bit: that rounds the update
away again (Phase 0 finding).

### 3.5 Base picker (`pick-base`)

The collection's base need not be the pretrained model. `pick-base` estimates,
for every candidate `c` and every other model `j`, the `auto` cost of `j`
relative to `c` (on a deterministic row sample, default 25%) and recommends
`argmin_c Σ_j cost(c → j)`. It also reports how much of each update the chosen
representation keeps.

## 4. File format

Both files are valid safetensors files: 8-byte little-endian header length,
JSON header, byte buffer. Every stream of every tensor is a separate uint8
entry named `<tensor>::<stream>`. Format metadata lives in `__metadata__`
(string → string, values are JSON):

`.mbp` metadata:
```
format = "MBP1", group_size, quant = "q4g",
tensors = {name: {kind, shape, dtype, sha256}}, root_sha256, source
```

`.mdp` metadata:
```
format = "MDP1", base_root_sha256, target_id, parent_id, created_at,
tensors = {name: {kind, shape, dtype, sha256_out}}, root_sha256_out,
fingerprint (optional), eval (optional), signature (optional, ed25519)
```

`sha256_out` is the hash of the tensor **after apply** (codes ‖ scales, or raw
bytes). The loader recomputes it; mismatch → reject.

**Root hash**: sha256 over the sorted list of `name ‖ 0x00 ‖ sha256` lines.
Independent of sharding and file order.

**Alignment rules**: same name + same shape → delta; shape mismatch (vocab
growth) → `raw`; tensor only in fine-tune → `raw`; tensor only in base →
listed as `deleted`; non-float → `raw`. Never silently misaligned.

**Non-weight files** (tokenizer, config, chat template) are carried as `raw`
uint8 entries under `__files__/<path>`.

## 5. Encoder pipeline

1. Align tensors (§4 rules).
2. Per tensor choose mode by size vs. output error (Lagrangian bit allocation by
   sensitivity). v1: `grid4` for all eligible 2-D tensors, `raw` otherwise.
3. Optional calibration (Phase 2): shared-grid GPTQ with `H = XXᵀ` from
   calibration activations, base = `deq(Q(B))`.
4. Quality gate: short held-out perplexity check; packer refuses to emit past
   a threshold; results recorded in `eval`.

## 6. Runtime

- **Patch mode**: apply `grid4` deltas tensor by tensor (integer add). Swap is
  either double-buffered (2× during swap) or in-place with a short drain
  (~100 ms pause); the operator picks. Rollback = reload base codes for touched
  tensors from the pristine `.mbp` (mmap).
- **Adapter mode**: base resident once; `y = deq(W)x + B(Ax)`; batched
  multi-adapter kernels reused from Punica / S-LoRA / vLLM, not written anew.

## 7. Safety

Parser: bounds checks on every offset, size limits, no pickle, fuzz-tested.
A matching hash proves the bytes are the ones published, **not** that the
model is safe; deltas can carry backdoors. Signatures identify the publisher.

## 8. Phase plan and gates

| Phase | Work | Gate |
|---|---|---|
| 0 | Measurement tool on real pairs: delta RMS, fraction moved, codes changed on base grid, escape rate, estimated size | G0: ≥1 real pair with estimated delta < 20% of 4-bit model |
| 1 | `q4g` base pack, `grid4` delta pack, apply, verify, CLI, conformance vectors | G1: deterministic decode; tamper detected; delta < 30% of 4-bit model on a low-LR pair |
| 2 | Calibrated shared-grid rounding + lm-eval | G2: within 1% of fine-tune's own 4-bit quality; small-update erasure measured |
| 3 | Signatures, fingerprints, quality gate, GGUF/LoRA export | G3: pack/apply/verify on laptop |
| 4 | Patch runtime + swap | G4: <200 ms swap, rollback tested |
| 5 | Adapter mode, LoftQ re-fit, multi-adapter serving | G5: 10 fine-tunes in 8 GB |
| 6 | Demo, benchmark vs plain 4-bit / BitDelta / DeltaZip, write-up | Ship |

## 9. Known risks

- **Small-update erasure**: fine-tune changes below one grid step round away.
  Measured in Phase 0 (`codes changed` metric) and Phase 2 (quality). If it
  bites, those fine-tunes go to adapter mode.
- Full fine-tunes with high LR: high escape rates, deltas approach full 4-bit
  size. Reported honestly.
- Base re-quantization invalidates all its deltas (by design, D1).

## 10. Prior art

LoRA, QLoRA, LoftQ, S-LoRA, Punica, vLLM multi-LoRA, LoRAX, GPTQ, AWQ,
BitDelta, DeltaZip, Delta-CoMe, ComPEFT, DARE, TIES-merging, task arithmetic,
Hugging Face Xet storage. Novelty claimed: the shared-grid integer delta,
the format, integrity model and safe hot-swap — not delta compression itself.
