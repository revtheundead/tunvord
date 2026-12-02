# AVX2 kernels

AVX2 with FMA and F16C, chosen at start-up when the CPU has all three. The x86-64 baseline has no FMA.

| Kernel | Scalar reference | Equality test |
|---|---|---|
| `q8_0_rows_avx2` | `matvec_rows` for Q8_0 | `Simd.Q8_0MatchesScalarReference`: 1 to 40 blocks, 50 rounds of random values and scales, 3 rows each, and the largest possible sums, compared bit for bit |
| `bf16_rows_avx2` | `matvec_rows` for BF16 | `Simd.Bf16MatchesScalarReference`: 1 to 70 columns by 1 to 9 rows, random bits including subnormals, compared bit for bit |

`TinyModel.EveryInstructionSetGivesTheSameBits` also compares a whole model's logits.

## Speed

Matrix-vector product, one thread, on a laptop (Core i7-9750H, `ubuntu:24.04` container under WSL 2, GCC 14, release build), 2026-12-02.

| Kernel | Matrix | Scalar | AVX2 | Speedup |
|---|---|---|---|---|
| Q8_0 | 16 x 1024 | 14.14 µs | 1.298 µs | 10.9x |
| Q8_0 | 3072 x 1024, 3.3 MB | 2,641 µs | 269.2 µs | 9.8x |
| BF16 | 16 x 1024 | 54.42 µs | 0.979 µs | 56x |
| BF16 | 3072 x 1024, 6.3 MB | 11,292 µs | 310.7 µs | 36x |

The BF16 scalar reference is slow on x86 because the baseline has no FMA instruction, so every `std::fma` is a library call. The scalar reference is also built without auto-vectorisation. These are gains over the reference, not over the best a compiler could do.

On GitHub's x64 runner (Xeon 6973P-C, GCC 14, release build), one thread, medians of 5 runs, kernel-bench run 46962311405. Runs of some kernels varied by up to 8%.

| Kernel | Matrix | Scalar | AVX2 | Speedup |
|---|---|---|---|---|
| Q8_0 | 16 x 1024 | 8.145 µs | 0.689 µs | 11.8x |
| Q8_0 | 3072 x 1024 | 1,752 µs | 149.1 µs | 11.8x |
| BF16 | 16 x 1024 | 20.04 µs | 0.653 µs | 31x |
| BF16 | 3072 x 1024 | 3,919 µs | 222.8 µs | 17.6x |
