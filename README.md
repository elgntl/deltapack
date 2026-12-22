# deltapack

Ship a base model once, then each fine-tune as a small delta pack.
Spec: [SPEC.md](SPEC.md). Status: Phase 0–1 reference implementation (NumPy, CPU).

```bash
pip install -e '.[test]'
deltapack measure  BASE_DIR FINETUNE_DIR --json report.json   # Phase 0: is this pair worth it?
deltapack pack-base BASE_DIR base.mbp                          # 4-bit base pack (q4g)
deltapack pick-base MODEL_A MODEL_B MODEL_C ...                # which model should be the base?
deltapack pack     base.mbp FINETUNE_DIR ft.mdp --id my-ft     # delta on the base's grid (grid4)
deltapack pack     base.mbp FINETUNE_DIR ft.mdp --method auto --base-weights BASE_DIR
deltapack apply    base.mbp ft.mdp ft.mbp                      # every tensor hash verified
deltapack verify   ft.mbp
deltapack export   ft.mbp ft-fp16.safetensors                  # dequantized, for other tools
deltapack export-lora ft.mdp lora_dir/                         # lowrank delta -> PEFT adapter (vLLM, LoRAX)
```

Chains — a delta on top of another delta (base → instruct → abliterated):

```bash
deltapack pack base.mbp INSTRUCT_DIR instruct.mdp --method auto --base-weights BASE_DIR
deltapack pack base.mbp ABLITERATED_DIR abl.mdp --on instruct.mdp \
       --method auto --base-weights INSTRUCT_DIR                # parent = base + instruct.mdp
deltapack apply base.mbp instruct.mdp abl.mdp abl.mbp          # whole chain, every hash verified
```

Each delta is bound to its exact parent: skipping or reordering a delta is
rejected. Unmerged deltas stack on a tensor (up to 8 layers); `grid4` flattens a
stack. The runtime serves chains in patch mode (`activate(d1, d2)`, `push`/`pop`)
and as stacked adapters (a request for `abl` gets `instruct` + `abl`). See SPEC §4.3.

Calibration, quality gate and signing (need `pip install torch transformers cryptography`):

```bash
deltapack calibrate BASE_DIR h_base.npz --tokenizer TOK_DIR     # layer statistics from chat text
deltapack calibrate FINETUNE_DIR h_ft.npz --tokenizer TOK_DIR
deltapack pack-base BASE_DIR base.mbp --calib h_base.npz       # GPTQ base, same format
deltapack pack base.mbp FINETUNE_DIR ft.mdp --method auto --base-weights BASE_DIR \
       --calib h_ft.npz --absorb --gate-kl 0.05 --tokenizer TOK_DIR
deltapack keygen key.pem key.pub && deltapack sign ft.mdp key.pem
deltapack verify ft.mdp --pubkey key.pub                       # hashes + signature
deltapack check ft.mbp ft.mdp --config FINETUNE_DIR --tokenizer TOK_DIR   # behaviour fingerprint
```

### Delta methods (`--method`)

| Method | What it stores | Best for | Options |
|---|---|---|---|
| `grid4` (default) | the fine-tune on the base's 4-bit grid; result is a plain 4-bit model | patch mode, zero runtime cost | — |
| `lowrank` | `U·V` factors of the update | LoRA merges, abliteration, small edits | `--energy 0.99 --max-rank 64` |
| `sign1` | 1-bit sign + scale per row (+ exact outliers) | experiments only: dominated by calibrated `lowrank` in every eval | `--outliers 0.01` (0 = pure 1 bit) |
| `auto` (recommended) | per tensor: `lowrank` where the update is low-rank (energy target reached within `--max-rank`), `grid4` where it is not | everything | all of the above |

Add `--calib h_ft.npz --absorb` for the best quality (see below).

`measure --methods lowrank,sign1,auto` compares them on a pair without packing.
`scripts/eval_pairs.py` measures real quality (KL vs the original fine-tune,
top-1 agreement, perplexity) for every method.

Models are a `.safetensors` file or a directory of shards (bf16/fp16/fp32).
Everything streams one tensor at a time: 7B packs built on a 15 GB RAM box (peak RSS ~7 GB), and a
pack needs only its own size on disk. Conv kernels (diffusion UNets) are coded
through the matrix view `[out, in·kh·kw]`. `pack.Applied` reads base + delta
lazily, without writing the applied pack.

## Results (Qwen2.5-0.5B, details in [docs/eval-results.md](docs/eval-results.md))

`auto` + calibration + absorb against the fine-tune quantized to 4-bit with
GPTQ (262.7 MB). KL vs the original fine-tune, lower is better:

| Fine-tune | Delta | Smaller by | Wiki KL (GPTQ 4-bit) | Chat KL (GPTQ 4-bit) |
|---|---|---|---|---|
| Abliterated (rank-1 edit) | 0.41 MB | 641× | **0.235** (0.243) | 0.158 (0.159) |
| Merged LoRA | 15.9 MB | 16.6× | **0.290** (0.402) | 0.238 (**0.220**) |
| Heavy full fine-tune | 89.9 MB | 2.9× | **0.226** (0.240) | **0.163** (0.168) |

### At 7B and on an image model (CPU, uncalibrated; [docs/eval3-results.md](docs/eval3-results.md))

| Fine-tune | Delta | Smaller than the 4-bit model by | Quality vs the fine-tune as plain 4-bit |
|---|---|---|---|
| Qwen2.5-7B-Instruct → abliterated | 2.0 MB | 1975× | same (chat KL 0.202 vs 0.205), refusals removed |
| Qwen2.5-7B-Instruct → Uncensored (SFT+DPO) | 22.6 MB | 179× | same (chat KL 0.174 vs 0.175) |
| SD1.5 UNet → DreamShaper-8 | 210 MB | 2.2× | same style; noise-prediction error 0.079 vs 0.077 |
| SD1.5 UNet → Realistic Vision 5.1 | 176 MB | 2.6× | about the same (0.079 vs 0.076) |

Chains: from one pretrained Qwen2.5-7B base pack, Instruct is a 296 MB delta and
abliterated a further 2.0 MB on top. Refusals are removed as in the fine-tune, wiki KL
matches plain 4-bit, and chat KL is 0.234 vs 0.205 (the gap comes from the heavy first step).

Choosing the base with `pick-base` (Instruct instead of the pretrained model)
makes the 4-model collection 2.5× smaller. Patch swaps pause serving for
44–110 ms on CPU.

## Tests

```bash
python -m pytest -q
```
