# Speed in 0.10.0

Measured on 2026-12-24 with 4 cores of an Intel Xeon at 2.3 GHz, 16 GB of memory and no GPU. The
models were already downloaded and in the system's file cache. Memory is the process's own,
without the model files, which are mapped from the disk.

| | 0.9.1 | 0.10.0 | Memory |
|---|---|---|---|
| `base` SmolLM2-135M | 3.7 s | 2.5 s | 0.1 GB |
| `base` Qwen2.5-0.5B-Instruct | 9.7 s | 7.0 s | 0.2 GB |
| `make` SmolLM2-135M → Instruct (a full retrain) | 69.5 s | 10.0 s | 0.2 GB |
| `make` Qwen2.5-0.5B-Instruct → Qwen2.5-0.5B (as large a change) | 264 s | 39.6 s | 0.6 GB |
| `make` Qwen2.5-0.5B-Instruct → abliterated | 5.2 s | 3.6 s | 0.2 GB |
| `make` from a LoRA adapter, 0.5B | 2.6 s | 1.9 s | 0.3 GB |
| `merge` of two low-rank deltas, 0.5B | 4.4 s | 4.2 s | 0.3 GB |
| `merge` of two retrained deltas at strengths 0.5 and 0.3, 135M | 62 s | 14 s | 0.7 GB |
| `get` of the retrained 135M | 4.6 s | 1.8 s | 0.2 GB |
| `load` of the same: its weights as PyTorch tensors | 2.8 s | 1.2 s | |
| `gguf` of the same (f16) | 10.4 s | 6.4 s | 0.2 GB |
| `gguf` of the abliterated 0.5B, `q6_k` | 16.0 s | 7.8 s | 0.7 GB |
| `from-gguf` of the abliterated 0.5B, `Q4_K_M` | 37.7 s | 23.8 s | 1.1 GB |
| `make` from the same file | 53.5 s | 27.1 s | 0.3 GB |

What stays the same:

- Base packs and GGUF files are byte for byte those of 0.9.1.
- Deltas hold the same weights: `root_sha256_out`, the hash over all rebuilt tensors, and the kind
  and hash of every tensor are equal. Their files are 0 to 2.2% smaller.
- 0.9.1 reads the new deltas, and faster than its own (4.0 s instead of 4.6 s for the `get` above).

## Where the time went

In 0.9.1, `make` on a retrained model used 2.8 of 4 cores. 60% of the time was compression, 24% the
rounding of the weights, 8% the search for a low-rank change.

**Compression.** The codes that a retrain changes are close to noise. xz at its highest setting
looks for repeats that aren't there. So each kind of data now has settings of its own:

- *Which codes changed* (one bit each) and *the codes of groups with their own scale*: Huffman
  coding alone (zlib without its search) gives the same size as xz. It writes about 30 times as
  fast and reads 5 times as fast.
- *How the codes changed*, *scales*, *places* and *changes of 8-bit codes*: xz, set for numbers of
  1, 2 or 4 bytes and with a shorter search. This is where the files get smaller.
- Some deltas do have repeats. A sample of the data decides between the quick setting and a
  thorough one, which is why no delta gets larger.

**Several tensors at once.** A model has many small tensors and a few large ones. Now both the
tensors and the pieces of a large one are spread over the cores, up to a quarter of the free memory.

**Less math for the same numbers.**

- The curve that stretches small changes was a binary search for each weight. A table now says
  where to look. That is 3 times as fast for the whole step, with the same bits.
- A retrained tensor has no low-rank change. The search for one now stops when its first look at
  the tensor catches less than half of the energy it would need. If 64 directions held the 99%
  that is asked for, the first look would catch over 90% (Halko, Martinsson and Tropp 2011,
  theorem 10.5; the least in our tests with the hardest spectra was 93%).
- Scales are searched for in one array, without copies.

## On a GPU

`base`, `make` and `merge` run these steps on an NVIDIA GPU if there is one: choosing scales,
rounding, comparing, stretching small changes, and blending codes. The files are the same as from
the CPU because every step is a single fp32 operation, which CPU and GPU round alike, and sums are
added in numpy's order. Before its first use the GPU is compared with numpy on made-up weights,
and it isn't used if a single bit differs. The
[GPU check notebook](https://colab.research.google.com/github/elgntl/deltapack/blob/main/notebooks/gpu_check.ipynb)
compares whole files and times both. On Colab (Tesla T4, 2 CPU cores, 2026-12-25) all files were
the same:

| Qwen2.5-0.5B | CPU | GPU |
|---|---|---|
| `base` | 26.1 s | 11.8 s |
| `make`, Qwen2.5-0.5B → Instruct (a full retrain) | 159.0 s | 120.2 s |
| `merge` of two retrained deltas at strengths 0.5 and 0.25 | 223.0 s | 198.9 s |

A delta of a retrain and a merge gain less, because the GPU does only a part of their work:
compressing, hashing and reading stay on the CPU.

The abliterated 0.5B, loaded onto the T4 in 1.7 s, generates 34.7 tokens/s; the same model loaded
by plain transformers 35.2 tokens/s.
