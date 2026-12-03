# AVX2 kernels

AVX2 with FMA and F16C, chosen at start-up when the CPU has all three. The x86-64 baseline has no FMA.

| Kernel | Scalar reference | Equality test |
|---|---|---|
| `q8_0_rows_avx2` | `matvec_rows` for Q8_0 | `Simd.Q8_0MatchesScalarReference`: 1 to 40 blocks, 50 rounds of random values and scales, 3 rows each, and the largest possible sums, compared bit for bit |
| `bf16_rows_avx2` | `matvec_rows` for BF16 | `Simd.Bf16MatchesScalarReference`: 1 to 70 columns by 1 to 9 rows, random bits including subnormals, compared bit for bit |
| `q4_k_rows_avx2` | `matvec_rows` for Q4_K | `Simd.Q4_KMatchesScalarReference`: 20 block counts, 50 rounds of random bytes, 3 rows each, and the largest possible sums, compared bit for bit |
| `q6_k_rows_avx2` | `matvec_rows` for Q6_K | `Simd.Q6_KMatchesScalarReference`: the same |
| `dot_f32_avx2`, `add_f32_avx2` | `attention_dot`, `attention_add` on F32 keys and values | `Simd.AttentionF32MatchesScalarReference`: whole attention calls over random lengths, head sizes and chunk counts, compared bit for bit |
| `dot_f16_avx2`, `add_f16_avx2` | the same on F16 keys and values | `Simd.AttentionF16MatchesScalarReference`: the same |

`TinyModel.EveryInstructionSetGivesTheSameBits` also compares a whole model's logits.

## Speed

Matrix-vector product, one thread, on a laptop (Core i7-9750H, `ubuntu:24.04` container under WSL 2, GCC 14, release build), 2026-12-02.

| Kernel | Matrix | Scalar | AVX2 | Speedup |
|---|---|---|---|---|
| Q4_K | 16 x 1024 | 19.05 µs | 1.004 µs | 19.0x |
| Q4_K | 3072 x 1024, 1.8 MB | 3,619 µs | 199.3 µs | 18.2x |
| Q6_K | 16 x 1024 | 24.34 µs | 1.272 µs | 19.1x |
| Q6_K | 3072 x 1024, 2.6 MB | 4,962 µs | 239.6 µs | 20.7x |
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

On another GitHub x64 runner (AMD EPYC 9V45, GCC 14, release build), one thread, medians of 5 runs on 2026-12-03, kernel-bench run 47006933853. GitHub gave a different machine from the one above, so the two tables aren't comparable.

| Kernel | Matrix | Scalar | AVX2 | Speedup |
|---|---|---|---|---|
| Q8_0 | 16 x 1024 | 10.29 µs | 0.462 µs | 22.3x |
| Q8_0 | 3072 x 1024 | 1,965 µs | 91.28 µs | 21.5x |
| Q4_K | 16 x 1024 | 10.75 µs | 0.535 µs | 20.1x |
| Q4_K | 3072 x 1024 | 2,055 µs | 101.5 µs | 20.2x |
| Q6_K | 16 x 1024 | 17.79 µs | 0.824 µs | 21.6x |
| Q6_K | 3072 x 1024 | 3,429 µs | 157.7 µs | 21.7x |
| BF16 | 16 x 1024 | 35.75 µs | 0.529 µs | 67.6x |
| BF16 | 3072 x 1024 | 7,484 µs | 107.8 µs | 69.4x |

## Speed: attention

One query head of 128 values over 256 positions of F16 keys and values (8 chunks), one thread, on the laptop above, 2026-12-03, medians of 5 runs: scalar 902 µs, AVX2 64.1 µs, **14x**. The AVX2 runs varied by 15%, so read it as "more than ten times". The softmax inside it is still scalar.
