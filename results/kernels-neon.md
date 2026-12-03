# NEON kernels

Two sets. The `neon` kernels are Armv8.0-A without the dot-product instructions, so they run on the Raspberry Pi 3's Cortex-A53 and the Pi 4's Cortex-A72. The `neon-dot` kernels replace the three quantised matrix products on CPUs that report the dot-product instructions (a Raspberry Pi 5, most Arm servers), chosen at start-up.

| Kernel | Scalar reference | Equality test |
|---|---|---|
| `q8_0_rows_neon` | `matvec_rows` for Q8_0 | `Simd.Q8_0MatchesScalarReference`: 1 to 40 blocks, 50 rounds of random values and scales, 3 rows each, and the largest possible sums, compared bit for bit |
| `bf16_rows_neon` | `matvec_rows` for BF16 | `Simd.Bf16MatchesScalarReference`: 1 to 70 columns by 1 to 9 rows, random bits including subnormals, compared bit for bit |
| `q4_k_rows_neon` | `matvec_rows` for Q4_K | `Simd.Q4_KMatchesScalarReference`: 20 block counts, 50 rounds of random bytes, 3 rows each, and the largest possible sums, compared bit for bit |
| `q6_k_rows_neon` | `matvec_rows` for Q6_K | `Simd.Q6_KMatchesScalarReference`: the same |
| `dot_f32_neon`, `add_f32_neon` | `attention_dot`, `attention_add` on F32 keys and values | `Simd.AttentionF32MatchesScalarReference`: whole attention calls over random lengths, head sizes and chunk counts, compared bit for bit |
| `dot_f16_neon`, `add_f16_neon` | the same on F16 keys and values | `Simd.AttentionF16MatchesScalarReference`: the same |
| `q8_0_rows_neon_dot` | `matvec_rows` for Q8_0 | `Simd.Q8_0MatchesScalarReference`, on CPUs with the dot-product instructions |
| `q4_k_rows_neon_dot` | `matvec_rows` for Q4_K | `Simd.Q4_KMatchesScalarReference`, the same |
| `q6_k_rows_neon_dot` | `matvec_rows` for Q6_K | `Simd.Q6_KMatchesScalarReference`, the same |

`TinyModel.EveryInstructionSetGivesTheSameBits` also compares a whole model's logits.

## Speed: Q8_0

Q8_0 matrix-vector product, one thread, on GitHub's Arm runner (Neoverse-N2, Ubuntu 24.04, GCC 14, release build), medians of 5 runs on 2026-12-02: kernel-bench run 46935463669, commit `f5d2980`.

| Matrix | Scalar | NEON | Speedup |
|---|---|---|---|
| 16 x 1024, fits in cache | 11.32 µs | 1.380 µs | 8.2x |
| 3072 x 1024, 3.3 MB | 2,154 µs | 265.5 µs | 8.1x |

The runs of each kernel varied by less than 1%. The scalar reference is built without auto-vectorisation, so this is the gain over the reference, not over the best a compiler could do. A shared runner's times are for reading, not for comparing across runs.

## Speed: BF16

Same runner, one thread, medians of 5 runs on 2026-12-02: kernel-bench run 46962311405.

| Matrix | Scalar | NEON | Speedup |
|---|---|---|---|
| 16 x 1024, fits in cache | 13.44 µs | 1.693 µs | 7.9x |
| 3072 x 1024, 6.3 MB | 2,585 µs | 375.3 µs | 6.9x |

## Speed: Q4_K and Q6_K

Same runner type, one thread, medians of 5 runs on 2026-12-03: kernel-bench run 47006933853. Runs varied by under 0.2%. Q8_0 and BF16 came out as above within 1%, except BF16's large matrix (353.0 µs, 6% faster).

| Kernel | Matrix | Scalar | NEON | Speedup |
|---|---|---|---|---|
| Q4_K | 16 x 1024 | 10.86 µs | 1.249 µs | 8.7x |
| Q4_K | 3072 x 1024, 1.8 MB | 2,085 µs | 239.0 µs | 8.7x |
| Q6_K | 16 x 1024 | 18.62 µs | 1.859 µs | 10.0x |
| Q6_K | 3072 x 1024, 2.6 MB | 3,576 µs | 356.8 µs | 10.0x |

## Not measured yet

The `neon-dot` kernels and the attention kernels have no timings on Arm hardware yet. Their equality tests passed under QEMU as a Cortex-A53 (`neon`) and a Cortex-A76 (`neon-dot`); a deliberately broken dot product failed on the A76 only.

## The Raspberry Pi 4

Whole-model speed is in `pi4-qwen3-0_6b-q4_k_m.md`. The kernels' ratio to the scalar reference isn't measured there.
