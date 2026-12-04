# Output gate: Qwen3-0.6B, Q8_0 and Q4_K_M against BF16

How far each quantised file moves tunvord's next-token distributions from tunvord's F32 compute on the BF16 weights. Measured as mean KL divergence and top-1 agreement on a fixed text set.

## The bar

Fixed before this gate existed, and not changed after it. A file passes if the one-sided 95% upper bound on tunvord's mean KL is at most **1.1 times llama.cpp's mean KL** for the same file, on the same text, against the same BF16 file. Quantisation error belongs to the format. The question is whether tunvord's kernels add any error on top of it. Top-1 agreement is reported without a bar.

## Run of 2026-12-04: both files pass

Scored positions are 64 to 126 of each window, as llama.cpp scores them: 12,600 positions in total.

| File | tunvord mean KL | KL upper bound (95%) | llama.cpp mean KL | Limit (1.1 x) | Verdict |
|---|---|---|---|---|---|
| Q8_0 | 0.00532 | 0.00560 | 0.005467 ± 0.000137 | 0.00601 | **pass** |
| Q4_K_M | 0.1453 | 0.1499 | 0.144996 ± 0.001699 | 0.1595 | **pass** |

tunvord's mean KL is 3% below llama.cpp's for Q8_0 and 0.2% above it for Q4_K_M. Both differences are within what the two tools' slightly different chunk positions could explain. Both upper bounds sit 6 to 7% under the limit. So this run finds no error from tunvord's kernels beyond the format's own, within the 10% the bar allows.

| File | tunvord top-1 | Top-1 lower bound (95%) | llama.cpp same top | Largest KL |
|---|---|---|---|---|
| Q8_0 | 94.94% | 94.60% | 95.12 ± 0.19% | 1.40 |
| Q4_K_M | 76.75% | 75.96% | 76.41 ± 0.38% | 5.31 |

Over every position (0 to 126, 25,400 positions), mean KL is 0.00876 for Q8_0 and 0.1977 for Q4_K_M. Early positions have little context, so they diverge more.

## A deliberate bug

A copy of the engine with one bug: attention scores scaled by 1/sqrt(64) (hidden size over heads) instead of 1/sqrt(128) (head dimension). It ran on the Q8_0 file.

| Compared against | Mean KL | KL upper bound | Top-1 | Top-1 lower bound |
|---|---|---|---|---|
| The unchanged engine on the same Q8_0 file | 0.2004 | 0.2065 | 72.17% | 71.38% |
| BF16, as the gate above compares | 0.2048 | 0.2109 | 71.75% | 70.96% |

Against BF16 it **fails** the Q8_0 bar: upper bound 0.211 against a limit of 0.00601, 35 times over. The bug moves the outputs more than Q4_K_M's quantisation does.

The statistical gate is for quantisation changes. An engine change has to keep the logits bit for bit, and the engine's tests check that. On this bug, 2 of 186 tests fail: the tiny model against transformers, and the end-to-end slice that every pull request runs.

## Method

- **Text.** The correctness check's text set ([`correctness-qwen3-0_6b.md`](correctness-qwen3-0_6b.md)): 200 windows of 128 tokens from five public-domain books, with the same seed. It was fixed before any output gate ran.
- **Runs.** `teacher_forced` over every window, F32 KV cache, one thread per process, GCC 14 `gcc-release` in Ubuntu 24.04. The reference is the BF16 file (SHA-256 `b3314af7…`) on the scalar BF16 path. The candidates are Qwen's Q8_0 file (`9465e63a…`) and a Q4_K_M file (`7022501b…`) quantised from the same BF16 file with llama.cpp v1.1.0, without an importance matrix. Engine SHA-256 `03119040…`; the bugged engine `3efb8ffd…`.
- **Statistics.** KL(reference ‖ candidate) per position, computed in float64 from the logits. Bounds come from 10,000 bootstrap resamples over windows, because positions within a window aren't independent.
- **llama.cpp's side.** `llama-perplexity --kl-divergence` with a 128-token context, F32 KV, on the decoded text of the same windows (SHA-256 `f46718df…`). llama.cpp v1.1.0, Release, GCC 15.2, `-ffp-contract=off`, `GGML_NATIVE=OFF`, 6 threads: 199 chunks; the BF16 base's perplexity is 58.57 ± 1.82. llama.cpp tokenises the joined text itself. Tokens merge at 4 window boundaries, so its chunks drift up to 4 tokens from these windows by the end. It is the same text, but not exactly the same positions.

Raw data: [`data/output-gate-qwen3-0_6b-2026-12-04.json`](data/output-gate-qwen3-0_6b-2026-12-04.json). Code: `python/src/tunvord/gate/output.py`.
