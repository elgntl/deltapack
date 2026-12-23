# Adaptive delta packs

Use the adaptive encoder, new in 0.6, for smaller model updates or to enforce a download limit. Existing commands keep the 0.5.1 encoder by default. Install it with `pip install -U deltapack`, or `pip install -U "deltapack[torch]"` for the KL check and model loading. All examples work with local checkpoint folders.

## Make and check a delta

```bash
deltapack base ./pretrained -o base.mbp
deltapack make base.mbp ./instruct --base-weights ./pretrained \
  --method auto-v2 --target-size 50MB --optimize quality -o instruct.mdp
deltapack info instruct.mdp
deltapack verify instruct.mdp
deltapack get base.mbp instruct.mdp -o ./rebuilt
```

`--target-size` includes the entire MDP file, including configuration and tokenizer changes, stream offsets, the header and padding. The base and earlier deltas are separate downloads. `50MB` means 50,000,000 bytes and `50MiB` means 52,428,800 bytes. A bare number is bytes. A later signature or other metadata edit can change the file size.

For a small file subject to a language-model quality gate, put representative prompts in a local UTF-8 file, one per line.

```bash
deltapack make base.mbp ./instruct --base-weights ./pretrained \
  --method auto-v2 --optimize size --max-kl 0.2 \
  --eval-text ./prompts.txt -o gated.mdp
deltapack info gated.mdp
```

The score is the mean KL divergence in nats from the fine-tune's next-token distribution to the assembled model's distribution at the same input positions. The first token of each prompt is not scored: it has no text before it, any 4-bit copy is far off there (about 9 nats on Qwen2.5-0.5B, against 0.13 for the other tokens), and it would make up most of a short prompt's mean. This uses the target tokenizer and the first 32 non-empty lines, truncated to 128 tokens each. Without a prompt file it uses the three short fingerprint prompts. Use representative held-out prompts for release decisions. The score applies to these tokens and this reconstruction, so choose a limit from a first run on your own prompts. Quantizing again for export or switching inference engines can change the result.

This check needs a local Transformers-compatible causal LM with safetensors weights, its config and tokenizer, RAM for an FP32 model, and temporary space for reference log probabilities. It uses local files only. The model is reused for the reference and reconstructed passes of each trial. If a size-first trial fails, the encoder tries intermediate allocations and then the highest-fidelity plan it found within the cap. Without `--target-size` the cap is the base pack's size, because a KL limit below what 4-bit packs reach would otherwise end in a copy of the whole model. It only publishes a trial that passes; if none does, the message gives the KL of the smallest and the best one. The scorer can run up to four times. Check `kl` and `eval_tokens` in `dp.info()`. Use `--max-kl` and `--eval-text` for these builds. The older `pack --stamp` and `--gate-kl` options belong to the legacy encoder.

### Python

```python
import deltapack as dp

base = dp.base("./pretrained", "base.mbp")
delta = dp.make(
    base, "./instruct", "instruct.mdp", method="auto-v2",
    base_weights="./pretrained", target_size="50MB", optimize="quality",
    max_kl=0.2, eval_text="prompts.txt",
)
dp.open(base, delta).verify()
print(dp.info(delta))
```

### How the encoder chooses

| Method | Useful case | Stored data |
| --- | --- | --- |
| `same` | Unchanged weights | A reference to the parent |
| `append_rows` | A longer embedding or output table with an intact prefix | New Q4 or Q8 rows |
| `replace_rows` | A few changed rows | Sorted row positions, codes and scales |
| `sparse_blocks` | Local changes smaller than rows | Sorted quantization group positions, codes and scales |
| `sparse` | A few changed scalar weights | Flat positions and FP16 updates |
| `lowrank+sparse` | A low-rank update with large exceptions | FP16 factors and FP16 corrections |
| `lowrank`, `sign1` | Structured or nearly binary updates | Existing unmerged layers |
| `grid4`, `grid8` | Changes on the parent's grid | Compressed code differences and escapes |
| `full` | A new or substantially different tensor | An independent quantized tensor, or raw bytes if ineligible |

The first five new method names, plus `full`, can also be requested directly. A forced indexed method uses a whole tensor if the layout cannot represent that change. An indexed update replaces codes and scales on a plain parent. A stacked parent can use an additional residual layer or flatten to a new grid. The layer limit is eight. `merge` adds `lowrank`, `sparse` and `lowrank+sparse` updates exactly, and copies a tensor that only one delta changes. Sparse and hybrid layers require a Q4 parent and matching original weights. For a direct PEFT adapter, use the ordinary LoRA importer or merge it into a checkpoint first.

- Supply the **immediate parent's original weights** with `--base-weights`, including when using `--on`. Without the flag they are found by name, as for `auto`, and a note says so when they can't be. Source hashes are checked when available (packs made with 0.5.1 or later). If an inferred source has changed, automatic selection continues with the available quantized choices. Incorrect explicitly supplied weights fail.
- `--optimize size` is the default without a cap. With both, spare bytes are used only to keep edits. In the unconstrained search it aims to keep adapters within the update energy tolerance and limits relative error to approximately 1.1 times a fresh quantized copy's error when that candidate exists. The existing `auto` method can deliver a smaller or more accurate result on some inputs.
- A small edit is far below 4-bit rounding error, so a tensor's overall error can't show whether the edit arrived. The encoder therefore measures the edit separately. It keeps at least about as much of it as `auto` does, and uses an update that carries all of it (within `--energy`) when that takes at most twice the bytes of new 4-bit codes. With a cap too small for every edit, the ones that fit are kept. A very small change to every weight arrives only in part, as with `auto` (about three quarters of it in one reinforcement-learned model we measured): an exact update would cost several times more.
- `--optimize quality` is the default with a cap. The planner starts with the smallest candidate per tensor. It pays for the edits themselves first (see below), then spends spare bytes on the largest estimated error reduction per added byte. It can keep original raw tensors. Without a cap this can approach full checkpoint size. The proxy combines squared reconstruction error with a penalty for losing updates. Supplying `--calib FILE` uses activation statistics from `deltapack calibrate` to weight the error and guide rounding.
- `--max-error 0.10` bounds each tensor's relative RMS error against its target, including inherited tensors. With calibration the ratio is measured in activation-weighted output space. `--max-rank`, `--energy` and `--outliers` control the search. Hybrid fitting also tries a trimmed SVD when a few entries dominate.
- Candidate ranking uses actual payload lengths plus an estimate of the per-tensor header. The final file uses exact serialized lengths, followed by a physical size check and a verified reconstruction. The greedy search can miss a feasible or better plan. A failed gate or insufficient budget leaves the requested destination untouched.
- Search can require several copies of the largest tensor in memory. Non-dominated alternatives use temporary storage beside the output. Allow extra space for the candidate streams and the final file. Use `--codec zlib` for faster trials.

### Hybrid updates on real fine-tunes

`lowrank+sparse` saves 74% on the synthetic benchmark below, but such changes are rare in practice. We sampled four weight matrices from each of 518 public fine-tunes of Qwen2.5, Qwen3, SmolLM2 and TinyLlama models. In 14 of them at least one matrix had a mostly low-rank change with a few large exceptions. We then encoded the three most mixed ones, plus three more with a clear change, with and without hybrid. The second and third in the table are almost identical to their base models. The sizes cover the changed weights only, compressed with zlib.

| Fine-tune | With hybrid (as shipped) | With a wider search |
| --- | ---: | ---: |
| farbodtavakkoli/OTel-Reranker-0.6B | 9.0% larger, keeps more of the change | 21.5% smaller, 0.1% larger when it must keep 99% |
| TheBlueObserver/SmolLM2-360M-Instruct-MLX | same | same |
| howkewlisthat/axsy-tinyllama | same | 0.3% smaller |
| danew87/SmolLM2-135M-Arithmetic-DPO | 0.1% smaller | 0.1% smaller |
| Macromrit/SmolLM2-135M-GRPO-Trained-For-Reasoning | same | less than 0.1% smaller |
| Corianas/Smol_thinker360_16bit | same | 1.6% smaller |

The wider search tried six densities from 0.01% to 1% at up to five ranks, on a sample of the layers for the larger models. The TinyLlama model was sampled in both columns. For the first model, 99 MB of the 131 MB delta is a resized vocabulary and the tokenizer, so even 21.5% would save about 5% of the file. Hybrid therefore stays part of the optional `auto-v2`.

## Build a collection

```bash
deltapack collection ./pretrained ./instruct ./arabic ./medical \
  --root ./pretrained --max-depth 2 --max-chain-bytes 5GiB \
  --max-error 0.12 -o ./family
```

Omit `--root` for the existing sampled base picker. The Python API accepts the model argument or its zero-based index as the root. The output directory must be new.

```python
import deltapack as dp

report = dp.collection(
    ["./pretrained", "./instruct", "./arabic", "./medical"],
    "./family-python", root=0, max_depth=2, max_chain_bytes="5GiB",
)
print(report["models"][2]["chain"])
view = dp.open_collection("./family-python", 2)
```

The planner grows a tree from the root. Each step adds the cheapest measured admissible edge from an included checkpoint to a remaining checkpoint. Candidate deltas use the actual reconstructed parent chain. The planner retains one best incoming candidate per remaining model. It can encode up to N(N−1)/2 directed edges after picking a root. Use small related families first. The greedy result depends on the root and can miss the global optimum.

`collection.json` lists models in input order, parents by index, relative pack paths in load order, output roots, bytes and reconstruction measurements. `total_bytes` sums each published pack once. Each member's `chain_bytes` includes the base. `--max-error` here applies to all floating weights together after reconstruction, including the base. `--max-kl` and `--eval-text` also apply to every member. `--max-load-ms` bounds one measured CPU reconstruction of all weights, excluding scoring, tokenization, model initialization and GPU transfer. Cache state and hardware affect timing. If the planner cannot reach every member within the limits, it leaves the collection unpublished.

## Compatibility and runtime

The containers still use MBP1 and MDP1. Readers need 0.6 or later to interpret the new kinds, 0.7 if the delta patches a changed tokenizer file, and 0.7.1 if the fine-tune was saved with its shared input and output table twice, which the delta stores once. To hand a model to an older runtime, use `deltapack get ... -o ./model-folder`. A baked MBP can retain sparse layers. Pure LoRA export remains limited to representable adapter layers. The server requires fixed shapes. Bake a resized vocabulary into a new base before serving.

The Torch backend can unpack Q4 base codes and adapter chains, expand sign bits, multiply factors and apply sparse corrections on the chosen device. Compressed grid streams, indexed replacements and integrity checks still use CPU work. The server checks matching output digests and can keep shared parameters in place on unscaled switches. A failed switch forces restoration on the next activation. The GPU path gave the same numbers as the CPU for every kind on a Tesla T4 (`notebooks/gpu_check.ipynb`). GPU timings and large-model memory use require measurement on the deployment hardware.

## Reproduce the synthetic benchmark

From an installed checkout run `python scripts/benchmark_adaptive.py --out my-results.json`. For the checked-in run, BLAS and OpenMP used one thread. The [raw measurements](adaptive-results.json) include pack and load timings, roots, payloads and seeds. Timing is a single CPU observation. These are synthetic weight edits with zlib, rank cap 16 and fixed randomness. The vocabulary example uses a 4,096 × 512 Q8 head and four appended rows. Other examples use 256 × 256 matrices. RMS is relative to the original floating-point target.

| Edit | auto bytes | auto-v2 bytes | auto RMS | auto-v2 RMS |
| --- | ---: | ---: | ---: | ---: |
| Append four vocabulary rows | 2,231,448 | 3,416 | 0.005345 | 0.005345 |
| Replace one row | 2,168 | 1,412 | 0.051965 | 0.084635 |
| Replace one block | 2,168 | 1,286 | 0.076034 | 0.083827 |
| Edit one scalar | 2,168 | 1,182 | 0.081452 | 0.081452 |
| Rank one | 2,168 | 2,208 | 0.079752 | 0.079752 |
| Rank one with spikes | 24,153 | 6,328 | 0.092586 | 0.080134 |
| Binary update | 37,256 | 11,816 | 0.080257 | 0.069823 |
| Dense update | 38,938 | 37,904 | 0.081067 | 0.081067 |

The vocabulary case produced identical weight roots and reduced the payload from 2,230,400 to 2,176 bytes. Some smaller updates trade precision for space. The pure rank-one case pays 40 extra header bytes. In the mixed case a 128 KiB limit produced 75,094 bytes at 0.080864 relative RMS. With 512 KiB it used 300,342 bytes at 0.010688. The three-model collection took 46,112 bytes with a single delta per chain and 42,952 bytes when a second hop was allowed.

Measure quality on representative prompts and application tasks before distributing real model updates.
