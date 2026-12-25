# deltapack — Specification v1

The optional [adaptive encoding extension](#11-adaptive-encoding-extension-06) is specified in §11,
and layers with [finer codes](#12-finer-layers-and-auto-v3-011) in §12.

Status: draft v1.17 (2026-12-25): layers with finer codes, and the auto-v3 encoder (§12). v1.16: xz and zlib settings by kind of stream (§3.3; no format change). v1.15: GGUF files as fine-tunes (§4.5.1, informative; no format change). v1.14: merges round so that every delta's change arrives at its strength, and keep low-rank changes exact next to a few new codes (§4.6; no format change). v1.13: `grid4` encoders with the original weights round so that small changes arrive in full (§3.2; no format change). v1.12: `copy` for a table that is stored twice, and xz streams with several blocks (§3.3). v1.11: changed model files as patches (§4.4). v1.10: adaptive encoding (§11); merging copies tensors one delta changes and adds sparse layers exactly (§4.6). v1.9: `source_weights_sha256` and standalone checks of whole tensors (§4); 8-bit zero groups escape (§3.2.1); pick-base estimates capped updates as grid4 (§3.5); lookup with packs that share a root (§4.7); the server after a failed swap, and stop strings while streaming (§6). v1.8: pack names and lookup, card fields (§4.7); strength per request, chat page and stop on disconnect in the server (§6). v1.7: 8-bit output layer `q8g` and its delta `grid8` (§3.1.1, §3.2.1); strength and merge (§4.6); Hub card tags for search (§4.7); more GGUF architectures and Q6_K merges (§4.5); the server (§6). v1.6: scale search and group 32 for base packs (§3.1), escapes beyond ±9 and in shrunken tensors (§3.2); GGUF export (§4.5, informative; merged tensors as Q8_0). v1.5: packs carry model files (§4.4). v1.4: delta chains and stacked layers (§4.3, §6). v1.3: conv kernels via the matrix view (§3.1), lazy apply (§6). v1.2 added §3.4 delta methods, §3.5 base picker, calibration, lzma, signatures, fingerprint, gate, PEFT export, runtime. Supersedes the v0 concept note.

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
decoder in `deltapack/` is the source of truth; faster decoders must match it
byte for byte.

### 3.1 Base quantization (`q4g`)

For a float tensor `W` of shape `[out, in]`, group size `G` (default 32 since v1.6;
64 before)
along `in` (`in % G == 0`; otherwise the tensor is stored `raw`).
A tensor of rank > 2 (a conv kernel `[out, in, kh, kw]`) is coded through its
**matrix view** `[out, in·kh·kw]` (row-major flatten; v1.3). Every method, digest
input and stream works on the view; the metadata `shape` stays the true shape,
and so does the shape bound into the digest. A conv lowrank delta exports as a
PEFT conv LoRA (`lora_A` = `V` as `[r, in, kh, kw]`, `lora_B` = `U` as `[out, r, 1, 1]`).

```
s     = scale of the group, fp16            (encoder's rule, below; s == 0 → s = 1)
q     = clip( round_half_even( fp32(W) / fp32(s) ), -8, 7 )   int8 storage
deq   = fp16( fp32(q) * fp32(s) )           single multiply, single rounding
```

Decoding needs only `q` and `s`; how `s` is chosen is the encoder's rule, recorded
in the base pack's `scale_rule` (informative):

- `amax7` (v1.0–1.5): `s = fp16(amax / 7)`, `amax = max |W[group]|` in fp32. Codes
  use −7..7 and the error is at most half a step.
- `search` (v1.6, default): `m` = the group's value of largest magnitude (signed);
  for each `d` in 7, 7.25, …, 9, `s = fp16(m / −d)`; keep the `s` with the least
  squared error after rounding and clipping (ties: the smaller `d`). Codes use all
  of −8..7 (`m` lands on −8 or just past it), `s` may be negative, and a few values
  may be clipped (|W| / |s| ≤ 9). This is GGML's Q4_0 choice of sign, plus a search.

On Qwen2.5-0.5B-Instruct (WikiText-2, llama.cpp, 30 × 512 tokens) perplexity goes
from 18.80 (amax7, G = 64) to 17.09 (search, G = 64) and 16.29 (search, G = 32; the
original model: 13.85, llama.cpp's own Q4_0 with an 8-bit embedding: 15.83); on
SmolLM2-360M from 16.45 to 15.33 and 14.50. G = 32 makes base packs 5–6% larger.

Rank-0/1 tensors, non-float tensors and tensors whose view `in` is not divisible
by `G` (e.g. SD's `conv_in`, `4·3·3 = 36`) are stored `raw` in their original dtype.

### 3.1.1 The output layer (`q8g`, v1.7)

A causal language model's output layer is stored with 8-bit codes: `lm_head.weight`
(or `embed_out.weight`), or, for a model that has neither (input and output share
weights), its input embedding (`*embed_tokens.weight`, `*wte.weight`,
`*word_embeddings.weight`). Only models whose `config.json` names a `…ForCausalLM`
architecture qualify when the embedding is used. `--output-bits 4` keeps it `q4g`.

```
G8    = 32 (fixed, whatever the pack's G)
s     = fp16( amax / 127 ), amax = max |W[group]| in fp32   (s == 0 → s = 1)
q     = clip( round_half_even( fp32(W) / fp32(s) ), -127, 127 )   int8
deq   = fp16( fp32(q) * fp32(s) )
```

Streams: `codes8` (int8, row-major view `[out, in]`), `scales` (fp16 `[out, in/32]`).
Digest: sha256 over `"q8g\0" ‖ repr((shape, 32)) ‖ codes8 ‖ scales`. A group is
exactly one GGML `Q8_0` block. On Qwen2.5-0.5B-Instruct (search, G = 32) this takes
perplexity from 16.29 to 15.76 (llama.cpp, as above) and the pack from 290 to
358 MB: its 152k-token embedding is 28% of the model. Where the output layer is a
smaller share (7B: about 7%), the cost is about 6%.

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

Which groups escape is the encoder's choice; the decoder only reads the escape
list. Since v1.6 the reference encoder escapes a group only when a code lands
beyond ±9 (the reach of a `search` scale); codes of 8 or 9 in size are clipped to
−8..7, as the base's own codes are. It also escapes, in a tensor whose weights
shrank as a whole (median over groups of max |F| / (max |qB| · |s|) below 0.95),
each group where that ratio is below 0.9: the base grid is too coarse for it. On
SmolLM2-360M, training step 2.40M → 2.56M (every tensor shrank, median ratio ≈ 0.74),
with amax7 / G = 64 packs, this took the update from 106 MB at perplexity 23.6 to
166 MB at 16.60 (a fresh pack: 196 MB, 16.47). Ordinary fine-tunes are not affected
(Qwen2.5-0.5B → Instruct: no tensor below 0.95; SD1.5 → DreamShaper: 1%).

Since v1.7 the reference encoder also escapes a group when its own `search` scale
(§3.1) fits it clearly better: when the squared error of `F`'s group quantized with
its own scale is below 0.8 × the error on the base grid. A small change keeps the
base grid (both errors are about equal); a group the fine-tune moved far gets its
own grid. With 8-bit output layers, KL to the target model (transformers, WikiText-2,
30 × 256 scored tokens):

| delta (grid4) | rule off | 0.5 | 0.8 (default) | fresh base pack |
|---|---|---|---|---|
| SmolLM2-360M step 2.40M → 2.56M | 213.5 MB, 0.0989 | 213.7 MB, 0.0966 | 215.1 MB, 0.0956 | 230.7 MB, 0.0962 |
| Qwen2.5-0.5B → Instruct | 156.6 MB, 0.1462 | 157.4 MB, 0.1455 | 189.2 MB, 0.1396 | 357.7 MB, 0.1390 |

At 0.8 a heavy delta is as close to the target as a fresh pack. Perplexity alone is
misleading here: on WikiText the Qwen delta without the rule scores 15.21 against the
fresh pack's 15.71, because weights whose change rounds away stay at the pretrained
model's values, which predict WikiText better; KL shows it is further from Instruct.

**Small changes (v1.13, encoder only).** Rounding `F` to the nearest code loses part of a
small change. The scales were searched to fit `W`, so fewer of its weights sit near a
rounding edge than chance would have, and a move of a few hundredths of a step rarely crosses
one: about 60% of such a change arrives, measured as `Σ(deq(q) − deq(qB))·(F − W) / Σ(F − W)²`.
An encoder that has the original weights `W` can correct for it. Per tensor, with `x = W/s`
and `u = |F − W| / |s|`:

```
G(d)  = share of the changed weights' edges (one above, one below; codes 7 and -8
        have one) that are within d steps, 0 ≤ d ≤ 1
u'    = floor(u) + G⁻¹(u − floor(u)), at most 0.1 step from u
qF    = clip( round_half_even( x + sign((F − W)/s) · u' ), -8, 7 );  qF = qB where F = W
```

Escape groups are coded as above. In a chain, a weight whose parent code is not the nearest,
because of this rule, counts as sitting on that edge. The reference encoder rounds to the
nearest code when it doesn't have `W`, when fewer than 4096 weights of the tensor changed, and
when `qB` aren't the nearest codes of `W` (a calibrated base pack). Decoding is unchanged:
every version reads these deltas.

### 3.2.1 Deltas on the output layer (`grid8`, v1.7)

`grid4`'s 8-bit twin, used for every changed `q8g` tensor of the same shape:
`qF_raw = round_half_even(fp32(F) / fp32(s))`; a group escapes when any
|qF_raw| > 127, when a base group with all zero codes acquires nonzero
weights, or when the shrink rule of §3.2 applies (with max |qB| over 8-bit codes).
The zero group needs a new scale because its original scale was a placeholder.
Escape groups get `s', q'` by §3.1.1. Streams (each compressed, §3.3): `diff`
(int16 `qF − qB` for every element, 0 in escape groups), `esc_idx` (int32 group
indices), `esc_scale` (fp16), `esc_codes` (int8, 32 per escape group). Apply:
`q = qB + diff` (must stay in −127..127), then escapes. The result is a `q8g`
tensor. An output layer whose shape changes (new tokens) is stored as a new `q8g`
tensor. LoRA layers on a `q8g` tensor are merged into it and coded as `grid8`.

A fine-tune that retrains the output layer pays for its finer grid: Qwen2.5-0.5B →
Instruct moves 35% of its 8-bit codes by 6 or more. Measured (KL to the target, as in
§3.2; grid4 elsewhere with the default escapes):

| output layer | Qwen2.5-0.5B → Instruct | SmolLM2-360M 2.40M → 2.56M |
|---|---|---|
| 4-bit base pack (`--output-bits 4`), grid4 | 123.7 MB, 0.1744 | 191.9 MB, 0.1727 |
| 8-bit, grid8 (default) | 189.2 MB, 0.1396 | 215.1 MB, 0.0956 |
| 8-bit, differences rounded to steps of 2 | 154.1 MB, 0.1424 | |
| 8-bit, steps of 4, clipping to 135 before escaping | 139.1 MB, 0.1448 | 214.7 MB, 0.0988 |

Coarser steps are an encoder choice the format allows (`quant.GRID8_STEP`,
`GRID8_LIMIT`); the reference encoder uses exact steps.

Without calibration, rounding is to the nearest code, or as under "Small changes". Calibrated rounding (GPTQ-style error
feedback on the shared grid, §5) is a Phase 2 encoder option; it changes only
the encoder, never the decoder.

### 3.3 Payload coding

Per tensor: `mask` = packed bitmask of nonzero `ΔQ`; `vals` = nonzero `ΔQ` as
int8; `esc` = escape group indices (int32), scales (fp16), codes (int8).
Each stream is compressed with **lzma (xz)** by default, or zlib (`--codec`).
Streams identify themselves by magic bytes, so decoders need no flag; every
decompression is capped at the stream's maximum legal size.

Since v1.12 the encoder writes long data as **one** xz stream with several blocks, so that
they can be compressed (and since 0.10 also read) at the same time: one block per 8 MiB, since
0.10 one per 2 MiB. This is ordinary xz: decoders of every version read it.

Since v1.16 (deltapack 0.10) the encoder also chooses the settings by the kind of stream.
This is up to the encoder and not part of the format; decoders of every version read the result.

| Stream | Encoder's choice |
|---|---|
| `mask`, `codes` (bits and codes that are nearly random) | zlib with Huffman coding only or run lengths, where that is as small as xz on a sample; else xz |
| `vals` | xz, `lc=4, lp=0, pb=0` |
| `diff` (int16) | xz, `lc=3, lp=1, pb=1`, a short search or a longer one, as a sample decides |
| `scales` (fp16) | xz, `lc=0, lp=1, pb=1` |
| `places` (growing int32) | xz, a short search with `lc=0, lp=2, pb=2` or a thorough one, as a sample decides |

So a delta made by 0.10 holds the same weights as one made by 0.9 (`root_sha256_out` is equal),
but its file differs. Base packs hold no compressed weights and stay the same byte for byte.
Measurements: [docs/speed-0.10.md](docs/speed-0.10.md).

Measured on a real merged-LoRA delta: lzma is 8.4% smaller than zlib, and the
order-0 entropy bound is only 12% below zlib; conditioning on the base code
adds < 1%. A dedicated context coder is therefore worth ~1.1×, not the 1.3–1.8×
estimated in v0, and is deferred.

Other tensor kinds: `raw` (original dtype bytes, used for norms, new tokens,
shape mismatches); `same` (identical to base, no payload); `lowrank` and
`sign1` (§3.4); `fine` (§12).

**`copy` (v1.12, deltapack 0.7.1).** Models with tied weights use one table as both the input
embedding and the output layer. Some training tools save a fine-tune of such a model with both,
equal. The delta then stores the table once, and the output layer's entry is
`{kind: "copy", of, shape, sha256_out}`: no payload, and the result is the resulting tensor
named `of`, with the same `shape` and `sha256_out`. `of` must be in the same delta, must not be
`copy` or `deleted`, and must result in a `q8g` or `raw` tensor; a reader refuses anything
else. The encoder uses it for an output layer (§3.1) that equals a table the base stores as
`q8g`, if the base has no such output layer or has it equal to that table too. Applying the
delta writes both tensors.

### 3.4 Delta methods (user-selectable, `--method`)

| Method | Result | Stored per tensor | Size | Serving |
|---|---|---|---|---|
| `grid4` | plain `q4g` tensor | ΔQ codes + escapes (§3.2) | data-dependent | patch mode, zero runtime cost |
| `lowrank` | `q4g+lowrank` | `U` fp16 `[out, r]`, `V` fp16 `[r, in]` | `2r(out+in)` bytes | adapter: `y = deq(W)x + U(Vx)` |
| `sign1` | `q4g+sign1` | sign bits, fp16 scale per row, optional exact outliers | ~1 bit/weight; ~1.3 with 1% outliers | adapter: `y = deq(W)x + Δ̂x` |
| `auto` | per tensor | v1.3: `lowrank` when the `energy` target is reachable within `max_rank` (`sign1` if that lowrank would cost > 8× `sign1`); `grid4` when it is not | | |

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

**Why `auto` prefers lowrank** (docs/eval-results.md): on all three real pairs
calibrated `lowrank` + absorb beat `sign1` end-to-end at similar size, even for a
heavy full fine-tune where rank 64 holds little of the update's weight energy,
and even on tensors where `sign1` had the lower per-layer output error.
Choosing per tensor by bytes, or by per-layer error, both lost quality.

**Why capped tensors go to `grid4`** (v1.3, docs/eval3-results.md): at 7B and on
SD1.5 the rank cap binds on heavy fine-tunes. On SD1.5 merges (96% of weights
moved, rank 64 keeps 34% of the update's energy), capped lowrank lost the
fine-tune's style; grid4 kept it at plain-4-bit quality in 2.2× fewer bytes.
On a 7B SFT+DPO fine-tune, capped lowrank cost 323 MB for the quality grid4
reaches in 22.6 MB. A pack containing `grid4` tensors serves in patch mode only;
`--method lowrank` gives an all-adapter pack.

### 3.5 Base picker (`pick-base`)

The collection's base need not be the pretrained model. `pick-base` estimates,
for every candidate `c` and every other model `j`, the `auto` cost of `j`
relative to `c` (on a deterministic row sample, default 25%) and recommends
`argmin_c Σ_j cost(c → j)`. It also reports how much of each update the chosen
representation keeps. When a matrix update exceeds the rank cap, the picker
estimates the default group-32 grid4 payload by encoding the sampled rows
and scaling their byte count to the full row count. Sampling, 8-bit output
layers and file overhead can still affect the final ranking.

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

A standalone delta check can verify the stored update streams and the full
replacement tensors (`raw`, `q4g` and `q8g`). Verifying the reconstructed
weights of a dependent update requires its parent.

Packs made from a full checkpoint may include `source_weights_sha256`. The
encoder computes the usual root over the original tensors' raw digests,
including each dtype and shape. For a full-model delta this describes its
target checkpoint. Baking the delta into a base pack preserves the field.
When source weights are supplied explicitly or located automatically, the
encoder compares them with this field in the parent before computing updates. A
mismatch refuses weights given explicitly; weights located automatically (from the
parent's `source`/`target_id`) are dropped instead, and `auto` falls back to `grid4`,
which needs none. Packs without the field remain readable. They lack this check.

**Root hash**: sha256 over the sorted list of `name ‖ 0x00 ‖ sha256` lines.
Independent of sharding and file order.

**Alignment rules**: same name + same shape → delta; shape mismatch (vocab
growth) → `raw`; tensor only in fine-tune → `raw`; tensor only in base →
listed as `deleted`; non-float → `raw`. Never silently misaligned.

### 4.3 Delta chains and stacked layers (v1.4)

A delta's parent is any applied model, named by `base_root_sha256`: a base pack,
or a base pack plus earlier deltas (`base → instruct → abliterated`). Nothing in
the `.mdp` changes; only its parent does.

- **Unmerged on unmerged.** When a `lowrank`/`sign1` delta lands on a tensor that
  already carries unmerged layers, the applied tensor becomes
  `kind = "q4g+stack"` with `layers = [{kind, delta_meta, streams}, …]`, bottom
  first, at most 8 (`MAX_LAYERS`). Layer `i`'s streams are stored as
  `<tensor>::d::<stream>` for `i = 0` and `<tensor>::d<i>::<stream>` above.
  A single layer keeps the v1 form `q4g+<method>`.
- **Digest chain.** `d₀ = digest(q4g base part)`,
  `dᵢ₊₁ = digest_unmerged(kindᵢ, dᵢ, streamsᵢ, metaᵢ)`; the tensor's `sha256` is
  the last one. Layer order and the parent are therefore bound by the hash: a
  delta applied to the wrong parent, a missing middle delta, or reordered layers
  are all rejected. One layer gives exactly the v1 digest.
- **Materialization.** `fp16( fp32(deq) + Σᵢ Δ̂ᵢ )`, summed in fp32 in layer
  order; one rounding, as for a single layer.
- **`grid4` on a stack flattens it**: the fine-tune is coded on the parent's base
  grid and the result is a plain `q4g` tensor (its layers are gone).
- **Encoding against a chain.** `lowrank`/`sign1` code `Δ = F − P` where `P` is
  the parent's *original* weights (`--base-weights`, e.g. the Instruct model),
  so nothing is re-rounded into 4-bit; `--absorb` fits `F − materialized(P)`,
  absorbing the whole chain's error so far.
- Packing and applying read the parent lazily (`open_chain(base, d1, …)`):
  intermediate packs need not exist on disk. CLI: `pack … --on d1.mdp`,
  `apply base.mbp d1.mdp d2.mdp out.mbp`.

Composing deltas that were each made from the *same* parent (instruct + an
unrelated style tune) is not a chain: it has no defined output hash and is an
approximation, like merging two LoRAs. v1.4 does not offer it.

### 4.3.1 Deltas from LoRA adapters

A PEFT LoRA adapter is packed without merging. Each targeted layer becomes a
`lowrank` entry with U = scale·B and V = A in fp16, where scale = alpha / r
(alpha / √r with rsLoRA; `rank_pattern` / `alpha_pattern` honored). Conv LoRA
uses the matrix view; `fan_in_fan_out` and embedding LoRA are transposed into the
same form. Where the base tensor is raw, base + ΔW is written as a raw tensor in
its dtype. `modules_to_save` tensors are coded with `grid4`. Untouched tensors are
`same`. Only tokenizer-type files from the adapter folder are carried (§4.4).
`method = "lora"` in the metadata. DoRA, QA-LoRA, trained biases and trainable
token indices are refused, because they are not a pure low-rank update.

### 4.4 Model files (v1.5)

A pack also carries the model's small non-weight files, so it is a complete
model: config, tokenizer, chat template, generation config.

- Taken from the top level of the model folder: names ending in `.json`, `.txt`,
  `.model`, `.jinja`, `.tiktoken`, at most 64 MiB each. Never code (`*.py`),
  never the safetensors index. Names must match `[A-Za-z0-9][A-Za-z0-9._-]*`
  (no paths); a loader rejects any other name.
- A loader that generates text uses `generation_config.json` when the pack has it:
  some models name the token that ends an answer only there.
- Each file is a uint8 entry `__files__/<name>`.
- `.mbp`: `files = {name: sha256}`, `files_root = root_hash(files)`.
- `.mdp`: `files = {name: {kind, sha256}}` with kind `same` (parent's copy,
  no bytes stored), `new` (bytes stored), `patch` (below) or `deleted`;
  `files_root_out` is the root hash of the resulting `{name: sha256}`. Applying
  checks every file hash and the files root, like tensors.
- Also recorded: `weights_name` (the weights file stem, e.g. `model` or
  `diffusion_pytorch_model`) and `source_dtype` (most common float dtype of the
  source weights), used when writing a normal model folder.
- Model names in `source` / `target_id` / `parent_id` are Hugging Face names as
  given, or only the folder name for local models: never a full local path.

Packs without these keys (v1.4 and earlier) stay valid; they carry weights only.

**Patches (v1.11, deltapack 0.7).** Training tools save the tokenizer again, so a
fine-tune's `tokenizer.json` often differs from the base's in a few lines of many
megabytes. A `patch` stores the difference. Its metadata entry has:

- `sha256`, `size`: hash and length of the resulting file (at most 64 MiB);
- `from` (optional): sha256 of the parent's file of the same name, which is the
  source. A parent with another version is refused. Without `from` the source is empty;
- `rewrite` (optional): only `"merge-pairs"`, applied to the source first (below);
- `payload_sha256`: hash of the stored bytes, so a delta can be checked on its own.

The stored bytes are one xz stream holding a `u32` step count, then three `u32` per
step `(fresh, start, copy)`, then all the new text; integers are little-endian. Each
step takes the next `fresh` bytes of the new text, then `copy` bytes of the source from
offset `start`. Every copy is at least 32 bytes long, except that the last step may copy
nothing when it has new text. A reader must refuse steps that leave the source, new text
that is left over or missing, and a result that is not `size` bytes long.

`merge-pairs` turns each vocabulary merge that is written on one line, `"a b"`, into the
layout tokenizers has saved since 0.20, `["a", "b"]` over four lines. It replaces every
match of this bytes regex (`^` and `$` match at line ends)

```
^( {1,16})"((?:[^"\\ \n]|\\.)+) ((?:[^"\\ \n]|\\.)+)"(,?)$
```

with `\1[⏎\1  "\2",⏎\1  "\3"⏎\1]\4`, where `⏎` is a line feed.

The encoder uses patches only if they save at least 16 KiB over the whole delta.
Otherwise the files are `new`, which every version since v1.5 reads. Base packs always
store whole files.

### 4.5 GGUF export (informative)

`q8g` maps to `Q8_0` the same way (`d = s`, the int8 codes as they are).
`q4g` maps to GGML `Q4_0` without requantizing: Q4_0 decodes a block of 32 as
`d·(nibble − 8)` with an fp16 `d`, so a q4g group of `G` (a multiple of 32) is `G/32`
blocks with `d = s`, `nibble = q + 8`. Q4_0 packs element `j` and `j + 16` of a block
in byte `j`. llama.cpp's Llama converter reorders q/k rows per head; whole rows move,
so groups stay intact. `raw` tensors are written as F32. A tensor with stacked layers
is merged and written as `Q8_0`, or, with `--lora`, its `lowrank` layers go into a
GGUF LoRA adapter (`lora_a = V`, `lora_b = U`, layers concatenated,
`adapter.lora.alpha = 0` so llama.cpp scales by 1). Merged tensors are not
requantized to 4 bits: a typical delta moves weights by about a tenth of a step, and
the scale search (§3.1) on base + Δ finds the base's own grid again, so rounding
puts most weights back on their base values. Measured on Qwen2.5-0.5B-Instruct
(KL to base + exact adapter in llama.cpp, WikiText-2): abliterated delta, Q4_0
merge 0.025 vs Q8_0 0.0025 (no delta at all: 0.034); a rank-16 LoRA delta, Q4_0
0.020 vs Q8_0 0.0032 (no delta: 0.021).

`--merge-type q6_k` stores merged tensors as GGML `Q6_K` (6.5625 bits per weight;
ggml's `quantize_row_q6_K_ref`, 96–98% of blocks byte-identical to ggml's own, the
rest differing in float summation order) where rows are a multiple of 256 values,
and `Q8_0` elsewhere. On TinyLlama-1.1B-Chat with a rank-32 LoRA on q/v (KL to the
exact merge in llama.cpp): no delta 0.0082, Q8_0 merge 0.00049 (704.5 MB), Q6_K merge
0.0029 (679.4 MB), base + `--lora` adapter 0.00040. Q6_K saves 3.6% of the file and
loses about a third of the delta's effect, so `Q8_0` stays the default.

Architectures (v1.7), each checked tensor by tensor against llama.cpp's converter on
small random models (`tests/test_gguf.py`): Llama and Mistral (q/k rows and biases
reordered), Qwen2/Qwen3, Gemma/Gemma 2/Gemma 3 (norm weights stored as `1 + w`;
`lm_head` dropped; Gemma 3's token embedding cut to the tokenizer's real size, which
takes whole rows), Phi-3 (fused qkv and gate/up kept as they are; for long-context
models the `rope_factors_long/short` tensors and the attention factor computed from
config.json, as the converter does).

### 4.5.1 GGUF import (informative, v1.15)

A GGUF file can be the fine-tune of a delta, or be written as a safetensors folder. Names,
row order and offsets are those of §4.5, the other way around. A pack made from a GGUF file
is an ordinary pack: nothing in the format says where the values came from, except
`target_id`.

A rounded block stores its grid: a scale `s` and, for some types, an offset `z`; code `c`
stands for `z + s·c`. Taken as they are, the values differ from the base nearly everywhere,
by the rounding. With the base's original weights `B` at hand the encoder uses the grid
instead. `moved(X) = V − round(X)`, where `V` are the file's values and `round` puts `X` on
the file's own grid; it is 0 where `X` rounds to the file's code. Which quantizer chose the
scales, and whether it used an importance matrix, doesn't matter. Borders of the rounding
get some slack (2⁻¹¹ of the weight) for types whose quantizers choose codes before they
round the scale to fp16.

1. `D = moved(B)`. If it is 0 everywhere, the tensor is the base's, exactly. This holds for
   every tensor the fine-tune left alone.
2. The expected value of `D` is the change, but each weight that crossed a border moved by a
   whole step. A low-rank part of the change is separated from that noise: singular values
   of `V − B` (or of `D`, if that is the smaller) above 1.1 times the largest one of the
   noise alone. For the noise, use `V − B − D`, or the remainder with random signs.
3. Repeat with the low-rank part `L` added to `B`: the remainder `R = moved(B + L)` is
   smaller, so its noise is too, and weaker directions show. Stop when `Σ|R|` falls by less
   than a fifth, after at most 6 rounds.
4. If `Σ|R|` is at most 15% of `Σ|D|`, the tensor is `B + L`. Otherwise it is `B + L + R`:
   the remainder is noisy, but right on average, so changes that aren't low-rank arrive.

For a model on its own (`from-gguf --base`), a tensor gets the file's values `V` instead if
`Σ R²` (or `Σ D²`, without a low-rank part) is above `Σ (V − B − D)²`: next to a change larger
than the rounding, `V` has less noise. A delta keeps `B + L + R`, whose unmoved weights cost
nothing to store.

Types: `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K` to `Q6_K`, `IQ4_NL`, `IQ4_XS`. Tensors of
other types, and all tensors if `B` isn't at hand, are used with the file's values. `F16`,
`BF16` and `F32` tensors are compared after rounding `B` to that type.

### 4.6 Strength and merging (v1.7)

**Strength** (`--strength α`, `load(..., strength=α)`) is a view, not a file: the last
delta of a chain applied at α, `W = P + α·(A − P)` where `P` is the parent's tensor and
`A` the delta's. `lowrank` layers the delta adds are scaled exactly (`U' = fp16(α·U)`);
other changed tensors are blended in fp32 and served as fp16 (GGUF: §4.5's merged
type). Tensors the delta adds or reshapes are used as they are, except a `copy` (§3.3) that
the parent doesn't have, which repeats its table at α too. α = 0 is the parent,
α = 1 the delta as made, α > 1 extrapolates. A strength view's root is
`sha256("<delta root>:strength=<repr(α)>")`, an identifier, not a content hash.

**Merge** (`deltapack merge BASE D1 D2 … [--strength a,b,…]`) writes one ordinary
delta equal to deltas made for the same parent applied together, each at an
optional strength (default 1: their changes add up). Per tensor:
- changed by none: `same`;
- changed by one delta, at strength 1: that delta's entry and streams, copied;
- only `lowrank`, `sparse` and `lowrank+sparse` layers (§11.2), on a `q4g` parent: one
  layer, `U = [a·U₁ | b·U₂ …]`, `V = [V₁; V₂ …]` (rank = the sum), sparse values summed
  by position: exact to fp16;
- such layers or indexed updates (§11.1) together with any other change, on a `q4g` parent:
  the same, with the other changes as sparse values, when those change at most 1/8 of the
  weights and the parent has room for a layer (v1.14; until v1.13 only with a kind of §11);
- otherwise: `P + Σ αᵢ(Aᵢ − P)` in fp32, coded on the parent's grid (`grid4` /
  `grid8`) with the rounding below, or written `raw`;
- added or reshaped (new tokens): copied from the one delta that does it, at strength 1
  only; two deltas reshaping the same tensor is an error;
- a `copy` that the parent doesn't have: a `copy` of the merged table, at any strength,
  since the parent uses that table for both. If the parent has the tensor, it stays a `copy`
  only while the merged table is the one it repeats.

**Rounding a merge (v1.14, encoder only).** The parent's values sit on whole steps of the
grid, and so do most changes of a `grid4` delta. Rounding their weighted sum to the nearest
code then fails as a whole: at strength 0.75 a change of one step arrives as a full step, at
0.25 not at all, and a low-rank change below half a step disappears. An encoder should
instead round a value `y` (in steps) to `floor(y)` or `floor(y) + 1`, the latter in a share
`y − floor(y)` of the cases, so that each change arrives at its strength on average. The
reference encoder takes the parent and the deltas in fp32 without the fp16 rounding of a
materialized tensor, and picks per tensor, separately for groups on the parent's scales
throughout and for all others:
- the nearest code, if with it `|Σ error·Tᵢ| ≤ 0.05·Σ Tᵢ²` for each delta's change
  `Tᵢ = αᵢ(Aᵢ − P)`;
- otherwise `floor(y) + 1` where `frac(k·φ) < y − floor(y)`, for the `k`-th value that isn't
  whole (`φ = 2654435769 / 2³²`).

`grid8` always uses the second rule. A merger should report `grid4` tensors in which less
than half of one delta's change arrives.

A model file changed by several deltas comes from the last one. The output carries
`method: "merge"` and `merged_from` (each input's target, root and strength); it is
verified like any delta. One delta with a strength writes that delta at that strength.

### 4.7 Hugging Face cards (v1.7)

`push` keeps a JSON table of the repo's packs between `<!-- deltapack:packs` markers
in the model card, and tags the repo `deltapack`, `deltapack-root-<first 16 hex of
each pack's root>` and, for each delta, `deltapack-on-<first 16 hex of the root it
needs>`. `pull` follows `base_root_sha256` through the `root` tags; `search` lists the
repos tagged `deltapack-on-<root>` and keeps the packs whose full `needs_root` matches
(then the deltas on those, to a depth of 3). Tags are hints; the card's full roots and
every hash are checked.

**Pack names (v1.8).** Tools take a pack as a file path, `org/repo/file.mdp`, or
`org/repo` (the repo's only `.mdp`, else its only `.mbp`; an error names the files
when there are several). Given a delta first, the packs below it are found by root,
in order: the delta's folder and the working folder; packs in the Hugging Face cache
(`models--org--repo/snapshots/*/`, which also works offline); then the Hub through
the `root` tags. Every candidate's root is checked against `base_root_sha256`.
Lookup skips already selected pack paths. A template-only delta can share
its parent's tensor root, so a repeated root alone does not establish a cycle.

**Card fields (v1.8).** `push` with no repo uses `<user>/<pack stem>-deltapack`. The
card's YAML header carries `library_name: deltapack`, the tags above, `base_model:`
the original models' Hub IDs (the packs' `source`/`target_id`) with
`base_model_relation: quantized`, and `license` when the packs share one license
(read from the original model's card; recorded in the pack table as `license`). The
generated text says how to use the repo (`chat`, `get`, `ollama`), lists the packs
with sizes, and names the original model and its license. A card's own text outside
the `<!-- deltapack:packs` … `<!-- deltapack:end -->` block is kept.

## 5. Encoder pipeline

1. Align tensors (§4 rules).
2. Choose the method (§3.4); `auto` decides per tensor.
3. **Calibration** (optional, `deltapack calibrate` → `--calib`): per-layer input
   statistics `H = XᵀX/N` from chat text (UltraChat rows 0–2000; evaluation
   uses disjoint rows). With `H`, every encoder minimizes the layer's *output*
   error `tr(ΔH Δᵀ)` instead of weight error:
   - `q4g` base and `grid4`: GPTQ error feedback on the fixed scale grid;
   - `sign1`: outliers chosen by `|Δ|·√diag(H)`, row scale `α = (rHsᵀ)/(sHsᵀ)`;
   - `lowrank`: SVD of `Δ·L` with `H = LLᵀ`, then `V ← V·L⁻¹`;
   - `--absorb` (LoftQ): lowrank fitted to `F − deq(Q(B))` at the rank chosen
     for `F − B`, so the adapter also cancels the base's 4-bit error in its
     directions.
   Calibration changes encoder choices only; the decoder and format are unchanged.
4. **Quality gate and stamp** (`--gate-kl`, `--stamp`): apply the delta, measure
   KL(fine-tune ‖ delivered) on held-out chat text, refuse to write the delta if
   above the threshold, record `eval` and the behaviour `fingerprint`.
5. **Signature** (`deltapack sign`): ed25519 over the canonical JSON of the
   metadata without the signature fields. Metadata holds every payload hash
   and the root, so the signature covers all bytes.

## 6. Runtime (prototype: `deltapack/runtime.py`)

- **Patch mode**: apply `grid4` deltas tensor by tensor (integer add). Swap is
  either double-buffered (2× during swap) or in-place with a short drain
  (~100 ms pause); the operator picks. Rollback = reload base codes for touched
  tensors from the pristine `.mbp` (mmap).
- **Adapter mode**: base resident once; `y = deq(W)x + B(Ax)`; batched
  multi-adapter kernels reused from Punica / S-LoRA / vLLM, not written anew.
  `export-lora` writes `lowrank` deltas as a standard PEFT adapter folder
  (`lora_A = V`, `lora_B = U`, `alpha = r` per module) for those servers.
- The prototype verifies every tensor before touching live weights (phase 1),
  then copies in one critical section (phase 2, the only pause), and routes
  each batch row to its own adapter.
- **Chains in patch mode**: `activate(d1, d2, …)` makes the live weights the
  whole chain with one pause; `push(d)`/`pop()` move the top; rollback is
  `activate()`. The runtime tracks the current root.
- **Stacked adapters**: an adapter whose parent is another loaded adapter's
  output (root match) serves as a stack; a request for the top adapter gets its
  parents too (`route(["abliterated"])` → instruct + abliterated), or names an
  explicit stack. An adapter can also sit on a patched state (heavy step patched
  with grid4, light step as an adapter). Roots are checked at load and per batch.
- **Lazy apply** (`pack.Applied`): reads base pack + delta one tensor at a time,
  checking each tensor's `sha256_out` as it is read, without writing the applied
  pack (`verify()` reads all and checks the root). Used by the 7B eval, where the
  applied 4 GB file did not fit the disk.
- **Server** (`deltapack serve`, `deltapack/serve.py`): an OpenAI-compatible HTTP
  server (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, with SSE
  streaming) over transformers. One model in memory; each delta or chain is a model
  name. A request for another name copies in the tensors that differ (decoded and
  hash-checked from the packs) and restores the base's for tensors the previous
  model changed; the live weights are then bit-identical to `load()` of that chain.
  Low-rank layers at the top of a tensor's chain are not written into the weights
  (0.8): their factors are hash-checked once, kept in memory (least recently used
  dropped above a quarter of the model's size) and added to the layer's output,
  y = Wx + αU(Vx), in fp32 for an fp16 model. That equals `load()` up to rounding.
  Only a plain `torch.nn.Linear` whose weight nothing else uses is served like this;
  a tied table or another module type gets its weights rewritten.
  If a swap fails, the server marks its live model as unknown and reports
  HTTP 503 on `/health` until the next successful activation. That activation
  reloads any weights potentially affected by the interrupted swap.
  Streaming holds back enough text to recognize stop strings split across chunks.
  Requests run one at a time. Deltas that reshape or delete tensors are refused
  (serve them from their own base pack). v1.8: a request may carry `strength` (0–4,
  §4.6) for its model's last delta (views are cached, at most 16); `/v1/models`
  entries carry `deltapack: {delta, model, max_tokens}`; `--max-tokens` caps every
  request; a client that disconnects stops its generation at the next token; `/`
  serves a chat page (no key needed for the page itself; the API calls it makes
  send the key).
- **Fingerprint check** (`deltapack check`): top-5 token IDs at every position of
  3 fixed prompts on the delivered model, compared with tolerance (≥ 90% equal
  top-1, ≥ 70% mean top-5 overlap).

## 7. Safety

Parser: bounds checks on every offset and header field, decompression caps,
no pickle, mutation-fuzzed (`tests/test_fuzz.py`); malformed metadata raises
`FormatError`, and a failed apply leaves no output or temp files. Packs are
written by a streaming writer (bounded memory) and published atomically.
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

## 11. Adaptive encoding extension (0.6)

MBP1 and MDP1 retain the v1.9 envelope. Existing kinds retain their previous semantics. Unknown kinds must be rejected. An adaptive delta declares `encoder=adaptive-1`. `optimize`, `target_bytes`, `max_error`, `max_kl`, `kl` and `eval_tokens` describe encoder choices or measurements. They have no effect on decoding. Decimal strings represent limits, counts and scores. All offsets below are zero-based. Tensor shapes use the row-major matrix view from §3.1.

### 11.1 Indexed quantized updates

`append_rows`, `replace_rows` and `sparse_blocks` carry `bits` (4 or 8), output `shape`, positive `count`, `streams`, `payload_sha256` and `sha256_out`. The parent must be plain q4g or q8g of the indicated precision and same trailing dimensions. The group width is the pack group size for 4 bits and 32 for 8 bits. Each stream uses `name::key` and the existing stream hash rule. The output digest covers the complete assembled tensor in the normal q4g or q8g representation.

- `append_rows` concatenates `count` rows after the old rows. The output row count equals the sum. Only this operation may grow the tensor.
- `replace_rows` replaces `count` whole rows in an unchanged shape.
- `sparse_blocks` replaces `count` complete groups. A block position equals row times groups per row plus column group.
- Both replacements include `idx` containing exactly `count` sorted, strictly increasing, in-range little-endian unsigned 32-bit positions. Appends omit it.
- `codes` stores all selected units in order, using the low nibble first and a bias of 8 for Q4 or signed bytes for Q8. `scales` stores one little-endian finite FP16 per group. Both streams must have exactly the implied lengths. Both codes and scales are replaced together.

### 11.2 Additive layers

`sparse` and `lowrank+sparse` use the existing unmerged layer envelope, stream prefixes, layer digest and stack limit from §4.3. Each has `delta_meta.nnz`, a little-endian unsigned 32-bit `idx` stream of absolute positions in the flattened matrix, and a little-endian FP16 `val` stream. Positions are strictly increasing and in range. Each stream has exactly `nnz` entries. Values must be finite. Hybrid layers also have the standard `rank`, `U` and `V` fields.

Decode a zero FP32 matrix for sparse or the FP32 product of the two factors for hybrid. Add each correction in FP32 at its indexed position. Accumulate layers in order as in §4.3 and round the resulting weights to FP16 once. Baked tensors use `q4g+sparse`, `q4g+lowrank+sparse` or `q4g+stack`.

[Conformance vectors](tests/test_adaptive.py) cover ordering, nibble layout, both precisions, stacking and payload mutation. The [encoder guide](docs/adaptive.md) describes the optional allocation algorithm and collection manifest. The manifest is a local inventory. Each referenced pack retains its own verification requirements.

## 12. Finer layers and auto-v3 (0.11)

### 12.1 The `fine` kind

A `fine` entry holds a tensor of the same shape as the parent's, with finer codes than the
parent's. It has `shape`, `grid`, `wide`, `streams`, `payload_sha256` and `sha256_out`. The
result is always a plain `q8g` tensor (§3.1.1), also when the parent is `q4g`, so every rule for
`q8g` tensors applies to it: digest, further deltas, export.

The base pack's group size must be a multiple of 32, and so must the matrix's columns. `q` and
`s` are the parent's codes and scales, without any unmerged layers (as `grid4`), and with each
scale repeated for its groups of 32. `j` is the stored matrix of differences:

| Parent | `grid` | Code | Scale |
|---|---|---|---|
| `q4g`, `q4g+…` | t ∈ 1, 2, 4, 8, 16: so many times finer | `clamp(t·q + j, −127, 127)` | `fp16(fp32(s) / t)` |
| `q8g` | k ∈ 1, 2, 4, 8, 16, 32: so many steps at once | `clamp(q + k·j, −127, 127)` | `s` |

`j` is stored row by row in two streams, each compressed as in §3.3:

- `codes`: if `wide` is false, two differences in a byte, the first in the low 4 bits, each as a
  4-bit two's complement number; an odd number of them ends with a zero. If `wide` is true, one
  signed byte for each. The least value (−8 or −128) says that the difference is in `far`.
- `far`: those differences, little-endian int16, in order.

A reader must refuse a `grid` that isn't in the table, streams that don't have exactly the
implied lengths, and a parent that is `raw` or has another shape. Versions before 0.11 refuse the
kind as unknown. [Conformance vectors](tests/test_fine.py) cover both parents and both widths.

Merging (§4.6) adds deltas up on the finest grid that one of them has on a tensor, or on t = 16 if
others than `fine` ones change it too, or not at strength 1; on a coarser one where codes would go
beyond ±127 and that costs more than it brings.

### 12.2 The auto-v3 encoder (informative)

`auto-v3` stores what changed little as `auto` does: `same` for equal tensors, `lowrank` where
that reaches the energy target with at most 1 bit per weight. The other layers become `fine`. If
there are none, the model isn't run. The question for these layers is how many bits each weight
gets. The answer is one formula for the whole model. For every weight, the encoder stores the
difference `j` with the least

    importance · error² + price · bits(j)

among the two whole numbers around the exact one, and 0.

**Importance.** Rounding changes the scores after a token by some `v`, and the KL to the fine-tune
by about `½ · vᵀ(diag(p) − p·pᵀ)v`. The fine-tune writes 128 texts of 96 tokens, starting from
where a user's message would start in its chat format, so no data is needed. For each token, a
random vector `u` with `E[u·uᵀ] = diag(p) − p·pᵀ` goes backwards through the model. With `x` the
input of a layer and `g` what arrives at its output, the KL of an error `E` in the layer is about
`½ · mean (gᵀEx)²`. Of this, the encoder keeps the sums over the rows and over the columns of each
layer: an error at (r, c) costs `rows[r] · cols[c] / total` per square. Other texts use other rows
and columns, so 30% of the importance is spread evenly, and 80% over the words of a word table.

**Price.** One price for a bit in all layers divides the bytes between the layers, and between the
weights of each, such that no byte would do more good elsewhere. By default a bit for every weight
has to be worth a KL of 0.08, and the price is lowered or raised if the result would otherwise be
worse or larger than `auto`'s. `--target-size` and `--max-kl` choose the price instead; for
`--max-kl` the finished delta is run on 32 further texts.

**Grid.** Each layer gets the `grid` with the least cost, found on a sample of its rows. `bits(j)`
comes from how often each difference is used, and is brought into line with the choice a few times.

**The change arrives in full.** 0 takes the fewest bits, and it keeps the parent's value. This
takes a part of every change away, always in the same direction. Rounding errors largely cancel
out in a layer's output, this doesn't. The encoder therefore aims a little further than the
fine-tune went, by so much that on average the whole change arrives.

**Errors that cancel out.** A layer adds up its columns, and inputs often move together. The
encoder goes through the columns and lets the later ones take back what rounding the earlier ones
did to the output (as GPTQ does), using how the inputs went together on the same texts, at half
strength. Layers with more than two inputs per output are left out: there it takes the most time
and memory, and brings little.

All of this only affects how `j` is chosen. Results of the measurement differ slightly between
computers, so unlike the other methods, `auto-v3` doesn't give the same file everywhere.
