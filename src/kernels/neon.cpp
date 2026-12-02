// PERF(results/kernels-neon.md): dot_q8_0_neon
#include "neon.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "tunvord/kernels/blocks.hpp"
#include "tunvord/kernels/numerics.hpp"

namespace tunvord::kernels {

namespace {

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

}  // namespace

float dot_q8_0_neon(const std::byte* row, const std::byte* xq, std::size_t cols) {
    static_assert(kPartials == 8, "two registers of four partials");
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

}  // namespace tunvord::kernels
#endif
