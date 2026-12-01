#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

// The scalar numerics every kernel is built from. These define tunvord's arithmetic: a later
// SIMD kernel must reproduce them bit for bit, so each one is written to have a single,
// explicit evaluation order.
//
// The rules (kept in one place so they're easy to check):
// - Float sums over a vector use kPartials partial sums. Element i (or block i, for quantised
//   rows) goes to partial i % kPartials, by explicit FMA, and the partials are combined by
//   combine_partials()'s fixed tree. Eight partials map onto one AVX2 register or two NEON
//   registers, so x86 and Arm can produce the same bits.
// - FMA only where written (std::fma); the build sets -ffp-contract=off and turns off
//   auto-vectorisation for the kernels library.
// - exp is one polynomial (exp_f32), used by softmax, attention and SiLU alike.
// - Rounding of activations to integers is round-half-even (std::nearbyint in the default
//   rounding mode), never std::round.
namespace tunvord::kernels {

inline constexpr std::size_t kPartials = 8;

using Partials = std::array<float, kPartials>;

// Adds the partials in a fixed tree: p[i] += p[i + 4], then p[i] += p[i + 2], then p[0] + p[1].
// This is the order of a horizontal sum that halves a vector register each step.
[[nodiscard]] float combine_partials(Partials p) noexcept;

// IEEE half to float, exact.
[[nodiscard]] float f16_to_f32(std::uint16_t h) noexcept;
// Float to IEEE half, rounding to nearest even, with overflow to infinity and NaN kept NaN.
[[nodiscard]] std::uint16_t f32_to_f16(float f) noexcept;
// bfloat16 to float, exact: the 16 bits are the float's top half.
[[nodiscard]] float bf16_to_f32(std::uint16_t b) noexcept;

// e^x for float x: range reduction by ln 2 with a two-part constant, a degree-7 polynomial on
// [-ln2/2, ln2/2] by Horner's rule with FMA, and scaling by 2^n in two exact steps. Within
// 2 ulp of the true value over the normal range; 0 below -104, infinity above 88.72, NaN kept.
[[nodiscard]] float exp_f32(float x) noexcept;

// x * sigmoid(x), written x / (1 + e^-x).
[[nodiscard]] float silu(float x) noexcept;

}  // namespace tunvord::kernels
