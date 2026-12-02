#pragma once

#include <cstddef>

// NEON kernels for the Armv8.0-A baseline (no dot-product instructions), which every 64-bit Arm
// core has, so there is no run-time check. Each gives the same bits as its scalar reference in
// rows.cpp for every input whose scales are finite.
namespace tunvord::kernels {

#if defined(__aarch64__)
// One Q8_0 weight row times one Q8_0 activation row; the same as dot_row(WeightType::q8_0, ...).
[[nodiscard]] float dot_q8_0_neon(const std::byte* row, const std::byte* xq, std::size_t cols);
#endif

}  // namespace tunvord::kernels
