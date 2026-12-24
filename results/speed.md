# Speed

Measured on 2 and 3 December 2026 with release builds (GCC 14, except the Raspberry Pi's static Zig build). These are single runs on machines that weren't isolated, so read them as rough figures.

## Whole model

| Machine | Model | Threads | New tokens/s |
|---|---|---|---|
| Laptop, Core i7-9750H (WSL 2) | Qwen3-1.7B BF16 | 3 | 4.59 (4.17 through `serve`) |
| Laptop, Core i7-9750H (WSL 2) | Qwen3-1.7B BF16 | 6 | 4.38 |
| Laptop, Core i7-9750H (WSL 2) | Qwen3-1.7B BF16 | 1 | 2.99 |
| Raspberry Pi 4, 1 GB | Qwen3-0.6B Q4_K_M | 4 | 7.5 through `serve` |
| Arm cloud runner, Neoverse-N2, 2 cores | Qwen3-0.6B Q8_0 | 2 | 23.9 |
| x86-64 cloud runner, Xeon 6973P-C, 1 core | Qwen3-0.6B Q8_0 | 2 | 15.2 |

Unless the row says `serve`, the figure is from `decode_bench` with 64 prompt and 64 new tokens, an F16 KV cache, the middle of 3 rounds. The `serve` figures are the extra time a 33-token reply takes over a 1-token reply.

**On the Raspberry Pi 4** (Model B, 905 MiB of usable memory), the server peaked at 519 MB, 390 MB of it the model file, and had room for one conversation of 1,024 tokens. A 21-token prompt and its first reply token took 1.9 s. The first request after starting took 8.1 s. The run was short and didn't throttle; a sustained load wasn't measured.

## Kernels

tunvord picks its SIMD kernels when it starts. Every one gives the same bits as its plain scalar version, checked by the `Simd.*` tests. Each figure is one thread multiplying a 3072 x 1024 matrix by a vector.

| Weights | AVX2, Core i7-9750H | Speedup over scalar | NEON, Neoverse-N2 | Speedup over scalar |
|---|---|---|---|---|
| Q4_K | 199 µs | 18x | 239 µs | 8.7x |
| Q6_K | 240 µs | 21x | 357 µs | 10x |
| Q8_0 | 269 µs | 9.8x | 266 µs | 8.1x |
| BF16 | 311 µs | 36x | 375 µs | 6.9x |

- **Attention:** the AVX2 kernels for F16 keys and values are about 14 times faster than scalar on the laptop.
- **What the speedups mean:** the scalar versions are built without auto-vectorisation, and BF16's is extra slow on x86 because the baseline has no FMA instruction. So these are gains over the reference, not over the best a compiler could do.
- **Not timed yet:** attention on Arm, and the `neon-dot` kernels for CPUs with the dot-product instructions, such as the Raspberry Pi 5. Their equality tests pass under emulation.
