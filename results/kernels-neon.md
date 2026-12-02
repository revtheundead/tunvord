# NEON kernels

Armv8.0-A NEON without the dot-product instructions, so they run on the Raspberry Pi 3's Cortex-A53.

| Kernel | Scalar reference | Equality test |
|---|---|---|
| `dot_q8_0_neon` | `dot_row` for Q8_0 | `Neon.DotQ8_0MatchesScalarReference`: 1 to 40 blocks, 50 rounds of random values and scales, 3 rows each, and the largest possible sums, compared bit for bit |

Speed: **not measured yet.** No Arm hardware has run these kernels, and times under an emulator say nothing about the real core. The Raspberry Pi 3 figures go here once it has been run.
