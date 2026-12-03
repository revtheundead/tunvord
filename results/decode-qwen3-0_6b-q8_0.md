# Whole-model speed: Qwen3-0.6B Q8_0

`decode_bench` (release build, GCC 14, F16 KV cache) on GitHub's shared runners, 2026-12-02, kernel-bench run 46962311405. Each figure is the middle of 3 rounds after a warm-up round. One run, not repeated: shared-runner times are for reading, not for comparing. Raw data: `data/decode-qwen3-0_6b-q8_0-2026-12-02.json`.

| Runner | Kernels | Threads | Prompt tokens, ms each | New tokens, ms each | New tokens/s |
|---|---|---|---|---|---|
| Arm, Neoverse-N2, 2 cores | NEON | 2 | 28.1 | 41.9 | 23.9 |
| Arm, Neoverse-N2 | NEON | 1 | 51.5 | 77.7 | 12.9 |
| Arm, Neoverse-N2 (8 + 8 tokens) | scalar | 2 | 168 | 217 | 4.6 |
| x86-64, Xeon 6973P-C, 2 hyperthreads of one core | AVX2 | 2 | 39.6 | 65.9 | 15.2 |
| x86-64, Xeon 6973P-C | AVX2 | 1 | 43.8 | 74.8 | 13.4 |
| x86-64, Xeon 6973P-C (8 + 8 tokens) | scalar | 2 | 252 | 336 | 3.0 |

A second run on 2026-12-03, kernel-bench run 47006933853 (64 + 64 tokens, not in the raw data): Arm gave 23.8 and 12.9 new tokens/s on 2 threads and 1, as above. The x64 runner was an AMD EPYC 9V45 and gave 17.8 on 2 threads and **18.9 on 1**: the second thread slowed it down.

SIMD rows use 64 prompt and 64 new tokens; scalar rows use 8 and 8, because they're slow, so the two aren't a like-for-like speedup. Only the matrix products have SIMD kernels: attention, norms, RoPE, SiLU and activation quantisation are still scalar.

The Raspberry Pi 4 runs the Q4_K_M file instead: `pi4-qwen3-0_6b-q4_k_m.md`.
