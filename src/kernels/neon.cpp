// PERF(results/kernels-neon.md): q8_0_rows_neon
// PERF(results/kernels-neon.md): bf16_rows_neon
//
// The Armv8.0-A baseline (no dot-product instructions), which every 64-bit Arm core has.
#if defined(__aarch64__)
#include <arm_neon.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "tables.hpp"
#include "tunvord/kernels/blocks.hpp"
#include "tunvord/kernels/numerics.hpp"

namespace tunvord::kernels {

namespace {

static_assert(kPartials == 8, "two registers of four partials");

constexpr std::size_t kStride = sizeof(BlockQ8_0);
constexpr std::size_t kValues = offsetof(BlockQ8_0, qs);

// The exact integer dot product of one block, as four lanes still to be added. Each pair of
// products is widened before the next is added, so even -128 * -128 can't overflow.
int32x4_t block_sum(const std::byte* w, const std::byte* a) {
    const auto* wq = reinterpret_cast<const std::int8_t*>(w + kValues);
    const auto* aq = reinterpret_cast<const std::int8_t*>(a + kValues);
    const int8x16_t w0 = vld1q_s8(wq);
    const int8x16_t w1 = vld1q_s8(wq + 16);
    const int8x16_t a0 = vld1q_s8(aq);
    const int8x16_t a1 = vld1q_s8(aq + 16);
    int32x4_t sum = vpaddlq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(a0)));
    sum = vpadalq_s16(sum, vmull_high_s8(w0, a0));
    sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(w1), vget_low_s8(a1)));
    return vpadalq_s16(sum, vmull_high_s8(w1, a1));
}

// The half-precision scales of four consecutive blocks, as floats (exact).
float32x4_t scales(const std::byte* blocks) {
    std::array<std::uint16_t, 4> d{};
    for (std::size_t i = 0; i < d.size(); ++i) {
        std::memcpy(&d[i], blocks + i * kStride, sizeof(std::uint16_t));
    }
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d.data())));
}

// Four blocks into four partials: partial i += sum of block i * (its two scales' product), by FMA.
float32x4_t add_four(float32x4_t partials, const std::byte* w, const std::byte* a) {
    const int32x4_t s01 = vpaddq_s32(block_sum(w, a), block_sum(w + kStride, a + kStride));
    const int32x4_t s23 =
        vpaddq_s32(block_sum(w + 2 * kStride, a + 2 * kStride), block_sum(w + 3 * kStride, a + 3 * kStride));
    const float32x4_t sums = vcvtq_f32_s32(vpaddq_s32(s01, s23));
    return vfmaq_f32(partials, sums, vmulq_f32(scales(w), scales(a)));
}

float dot_q8_0(const std::byte* row, const std::byte* xq, std::size_t cols) {
    const std::size_t blocks = cols / kQK;
    float32x4_t low = vdupq_n_f32(0.0F);
    float32x4_t high = vdupq_n_f32(0.0F);
    std::size_t b = 0;
    for (; b + kPartials <= blocks; b += kPartials) {
        const std::byte* w = row + b * kStride;
        const std::byte* a = xq + b * kStride;
        low = add_four(low, w, a);
        high = add_four(high, w + 4 * kStride, a + 4 * kStride);
    }
    Partials p{};
    vst1q_f32(p.data(), low);
    vst1q_f32(p.data() + 4, high);
    for (; b < blocks; ++b) {
        const std::byte* w = row + b * kStride;
        const std::byte* a = xq + b * kStride;
        std::uint16_t dw = 0;
        std::uint16_t da = 0;
        std::memcpy(&dw, w, sizeof dw);
        std::memcpy(&da, a, sizeof da);
        float& partial = p[b % kPartials];
        partial = std::fma(static_cast<float>(vaddvq_s32(block_sum(w, a))), f16_to_f32(dw) * f16_to_f32(da),
                           partial);
    }
    return combine_partials(p);
}

// Eight partials.
struct Eight {
    float32x4_t low;
    float32x4_t high;
};

// partials += eight bf16 values (each the top half of a float) * x, by FMA.
Eight add_bf16(Eight p, const std::byte* row, float32x4_t x_low, float32x4_t x_high) {
    const uint16x8_t v = vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const std::uint8_t*>(row)));
    const float32x4_t low = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16));
    const float32x4_t high = vreinterpretq_f32_u32(vshll_high_n_u16(v, 16));
    return {vfmaq_f32(p.low, low, x_low), vfmaq_f32(p.high, high, x_high)};
}

// The last cols % 8 values, then the fixed tree.
float finish_bf16(Eight partials, const std::byte* row, const float* x, std::size_t from, std::size_t cols) {
    Partials p{};
    vst1q_f32(p.data(), partials.low);
    vst1q_f32(p.data() + 4, partials.high);
    for (std::size_t i = from; i < cols; ++i) {
        std::uint16_t v = 0;
        std::memcpy(&v, row + 2 * i, sizeof v);
        p[i - from] = std::fma(bf16_to_f32(v), x[i], p[i - from]);
    }
    return combine_partials(p);
}

}  // namespace

void q8_0_rows_neon(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols, float* y,
                    std::size_t rows) {
    for (std::size_t r = 0; r < rows; ++r) {
        y[r] = dot_q8_0(w + r * stride, xq, cols);
    }
}

// Each row has two registers of partials, so one row alone would wait on every FMA. Four rows are
// run side by side; they are independent, so each keeps its own order.
void bf16_rows_neon(const std::byte* w, std::size_t stride, const float* x, std::size_t cols, float* y,
                    std::size_t rows) {
    const std::size_t whole = cols / kPartials * kPartials;
    const Eight zero{vdupq_n_f32(0.0F), vdupq_n_f32(0.0F)};
    std::size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const std::byte* r0 = w + r * stride;
        const std::byte* r1 = r0 + stride;
        const std::byte* r2 = r1 + stride;
        const std::byte* r3 = r2 + stride;
        Eight p0 = zero;
        Eight p1 = zero;
        Eight p2 = zero;
        Eight p3 = zero;
        for (std::size_t i = 0; i < whole; i += kPartials) {
            const float32x4_t x_low = vld1q_f32(x + i);
            const float32x4_t x_high = vld1q_f32(x + i + 4);
            p0 = add_bf16(p0, r0 + 2 * i, x_low, x_high);
            p1 = add_bf16(p1, r1 + 2 * i, x_low, x_high);
            p2 = add_bf16(p2, r2 + 2 * i, x_low, x_high);
            p3 = add_bf16(p3, r3 + 2 * i, x_low, x_high);
        }
        y[r] = finish_bf16(p0, r0, x, whole, cols);
        y[r + 1] = finish_bf16(p1, r1, x, whole, cols);
        y[r + 2] = finish_bf16(p2, r2, x, whole, cols);
        y[r + 3] = finish_bf16(p3, r3, x, whole, cols);
    }
    for (; r < rows; ++r) {
        const std::byte* row = w + r * stride;
        Eight p = zero;
        for (std::size_t i = 0; i < whole; i += kPartials) {
            p = add_bf16(p, row + 2 * i, vld1q_f32(x + i), vld1q_f32(x + i + 4));
        }
        y[r] = finish_bf16(p, row, x, whole, cols);
    }
}

}  // namespace tunvord::kernels
#endif
