# Model Delta

Ship a base model once, then each fine-tune as a small delta pack.
Spec: [SPEC.md](SPEC.md). Status: Phase 0–1 reference implementation (NumPy, CPU).

```bash
pip install -e '.[test]'
mdelta measure  BASE_DIR FINETUNE_DIR --json report.json   # Phase 0: is this pair worth it?
mdelta pack-base BASE_DIR base.mbp                          # 4-bit base pack (q4g)
mdelta pick-base MODEL_A MODEL_B MODEL_C ...                # which model should be the base?
mdelta pack     base.mbp FINETUNE_DIR ft.mdp --id my-ft     # delta on the base's grid (grid4)
mdelta pack     base.mbp FINETUNE_DIR ft.mdp --method auto --base-weights BASE_DIR
mdelta apply    base.mbp ft.mdp ft.mbp                      # every tensor hash verified
mdelta verify   ft.mbp
mdelta export   ft.mbp ft-fp16.safetensors                  # dequantized, for other tools
mdelta export-lora ft.mdp lora_dir/                         # lowrank delta -> PEFT adapter (vLLM, LoRAX)
```

Calibration, quality gate and signing (need `pip install torch transformers cryptography`):

```bash
mdelta calibrate BASE_DIR h_base.npz --tokenizer TOK_DIR     # layer statistics from chat text
mdelta calibrate FINETUNE_DIR h_ft.npz --tokenizer TOK_DIR
mdelta pack-base BASE_DIR base.mbp --calib h_base.npz       # GPTQ base, same format
mdelta pack base.mbp FINETUNE_DIR ft.mdp --method auto --base-weights BASE_DIR \
       --calib h_ft.npz --absorb --gate-kl 0.05 --tokenizer TOK_DIR
mdelta keygen key.pem key.pub && mdelta sign ft.mdp key.pem
mdelta verify ft.mdp --pubkey key.pub                       # hashes + signature
mdelta check ft.mbp ft.mdp --config FINETUNE_DIR --tokenizer TOK_DIR   # behaviour fingerprint
```

### Delta methods (`--method`)

| Method | What it stores | Best for | Options |
|---|---|---|---|
| `grid4` (default) | the fine-tune on the base's 4-bit grid; result is a plain 4-bit model | patch mode, zero runtime cost | — |
| `lowrank` | `U·V` factors of the update | LoRA merges, abliteration, small edits | `--energy 0.99 --max-rank 64` |
| `sign1` | 1-bit sign + scale per row (+ exact outliers) | experiments only: dominated by calibrated `lowrank` in every eval | `--outliers 0.01` (0 = pure 1 bit) |
| `auto` (recommended) | `lowrank` per tensor, `sign1` only where lowrank would be > 8× larger | everything | all of the above |

Add `--calib h_ft.npz --absorb` for the best quality (see below).

`measure --methods lowrank,sign1,auto` compares them on a pair without packing.
`scripts/eval_pairs.py` measures real quality (KL vs the original fine-tune,
top-1 agreement, perplexity) for every method.

Models are a `.safetensors` file or a directory of shards (bf16/fp16/fp32).
Processing is one tensor at a time for `measure`; packing currently holds the
output pack in RAM.

## Results (Qwen2.5-0.5B, details in [docs/eval-results.md](docs/eval-results.md))

`auto` + calibration + absorb against the fine-tune quantized to 4-bit with
GPTQ (262.7 MB). KL vs the original fine-tune, lower is better:

| Fine-tune | Delta | Smaller by | Wiki KL (GPTQ 4-bit) | Chat KL (GPTQ 4-bit) |
|---|---|---|---|---|
| Abliterated (rank-1 edit) | 0.41 MB | 641× | **0.235** (0.243) | 0.158 (0.159) |
| Merged LoRA | 15.9 MB | 16.6× | **0.290** (0.402) | 0.238 (**0.220**) |
| Heavy full fine-tune | 89.9 MB | 2.9× | **0.226** (0.240) | **0.163** (0.168) |

Choosing the base with `pick-base` (Instruct instead of the pretrained model)
makes the 4-model collection 2.5× smaller. Patch swaps pause serving for
44–110 ms on CPU.

## Tests

```bash
python -m pytest -q
```
