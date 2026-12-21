# Model Delta

Ship a base model once, then each fine-tune as a small delta pack.
Spec: [SPEC.md](SPEC.md). Status: Phase 0–1 reference implementation (NumPy, CPU).

```bash
pip install -e '.[test]'
mdelta measure  BASE_DIR FINETUNE_DIR --json report.json   # Phase 0: is this pair worth it?
mdelta pack-base BASE_DIR base.mbp                          # 4-bit base pack (q4g)
mdelta pack     base.mbp FINETUNE_DIR ft.mdp --id my-ft     # delta on the base's grid (grid4)
mdelta apply    base.mbp ft.mdp ft.mbp                      # every tensor hash verified
mdelta verify   ft.mbp
mdelta export   ft.mbp ft-fp16.safetensors                  # dequantized, for other tools
```

Models are a `.safetensors` file or a directory of shards (bf16/fp16/fp32).
Processing is one tensor at a time for `measure`; packing currently holds the
output pack in RAM.

## Early result (synthetic, rank-4 updates on 1024×1024 tensors)

| Update size (RMS vs weight) | Delta vs 4-bit pack | Update kept (cosine), shared grid | Same, fine-tune quantized on its own |
|---|---|---|---|
| 0.5% | 32× smaller | 0.13 | 0.13 |
| 2%   | 11.5× | 0.27 | 0.26 |
| 10%  | 3.8× | 0.60 | 0.59 |
| 30%  | 1.7× | 0.89 | 0.89 |

The shared grid costs nothing in fidelity versus plain 4-bit of the fine-tune.
Small updates are mostly rounded away by 4-bit **either way**: that is what
Phase 2 calibration must fix, and what real-model evals must measure.

## Tests

```bash
python -m pytest -q
```
