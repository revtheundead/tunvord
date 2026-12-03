# Whole-model speed: Qwen3-1.7B BF16 on a laptop

Core i7-9750H under WSL 2 (6 CPUs), on mains power, release build (GCC 14), F16 KV cache, 2026-12-03. `decode_bench`: the middle of 3 rounds after a warm-up round; `tunvord serve`: one run of three requests. Other programs were running on the machine (load 1.7 at the start), and nothing was pinned, so these are for reading, not comparing. Raw data: `data/decode-qwen3-1_7b-bf16-2026-12-03.json`.

| Run | Kernels | Threads | New tokens/s |
|---|---|---|---|
| Earlier figure: `tunvord serve`, recorded 2026-12-02 in whole seconds | scalar | 3 | **about 0.2 to 0.5** (2 to 5 s per token) |
| `decode_bench`, 8 + 8 tokens | scalar | 3 | 0.39 |
| `decode_bench`, 8 + 8 tokens | AVX2 | 3 | 3.59 |
| `decode_bench`, 64 + 64 tokens | AVX2 | 3 | **4.59** |
| `decode_bench`, 64 + 64 tokens | AVX2 | 6 | 4.38 |
| `decode_bench`, 64 + 64 tokens | AVX2 | 1 | 2.99 |
| `tunvord serve`, 33-token request minus 1-token request, over 32 tokens | AVX2 | 3 | **4.17** |

On the same 8 + 8 tokens, AVX2 is 9.1 times the scalar, with the same last token. Six threads were no faster than three. The three chat replies over the API were: "The capital of France is Paris.", "Here" (1 token), and "Here is the count from 1 to 50: **1, 2, 3, 4, 5, 6, 7," (33 tokens). The scalar reference is slow on x86 because the baseline has no FMA instruction.
