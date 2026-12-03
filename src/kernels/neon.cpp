// PERF(results/kernels-neon.md): q8_0_rows_neon
// PERF(results/kernels-neon.md): bf16_rows_neon
// PERF(results/kernels-neon.md): q4_k_rows_neon
// PERF(results/kernels-neon.md): q6_k_rows_neon
// PERF(results/kernels-neon.md): dot_f32_neon
// PERF(results/kernels-neon.md): dot_f16_neon
// PERF(results/kernels-neon.md): add_f32_neon
// PERF(results/kernels-neon.md): add_f16_neon
// PERF(results/kernels-neon.md): q8_0_rows_neon_dot
// PERF(results/kernels-neon.md): q4_k_rows_neon_dot
// PERF(results/kernels-neon.md): q6_k_rows_neon_dot
//
// The Armv8.0-A baseline, which every 64-bit Arm core has, and the _neon_dot kernels, which use the
// dot-product instructions by target attributes and are called only where isa.cpp found them.
#if defined(__aarch64__)
#include <arm_neon.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "k_scales.hpp"
#include "tables.hpp"
#include "tunvord/kernels/blocks.hpp"
#include "tunvord/kernels/numerics.hpp"

#define TUNVORD_NEON_DOT __attribute__((target("+dotprod")))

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

// The same integer sums as block_sum, by dot product: each lane adds four products exactly.
TUNVORD_NEON_DOT int32x4_t block_sum_dot(const std::byte* w, const std::byte* a) {
    const auto* wq = reinterpret_cast<const std::int8_t*>(w + kValues);
    const auto* aq = reinterpret_cast<const std::int8_t*>(a + kValues);
    const int32x4_t sum = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wq), vld1q_s8(aq));
    return vdotq_s32(sum, vld1q_s8(wq + 16), vld1q_s8(aq + 16));
}

TUNVORD_NEON_DOT float32x4_t add_four_dot(float32x4_t partials, const std::byte* w, const std::byte* a) {
    const int32x4_t s01 = vpaddq_s32(block_sum_dot(w, a), block_sum_dot(w + kStride, a + kStride));
    const int32x4_t s23 = vpaddq_s32(block_sum_dot(w + 2 * kStride, a + 2 * kStride),
                                     block_sum_dot(w + 3 * kStride, a + 3 * kStride));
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

TUNVORD_NEON_DOT float dot_q8_0_dot(const std::byte* row, const std::byte* xq, std::size_t cols) {
    const std::size_t blocks = cols / kQK;
    float32x4_t low = vdupq_n_f32(0.0F);
    float32x4_t high = vdupq_n_f32(0.0F);
    std::size_t b = 0;
    for (; b + kPartials <= blocks; b += kPartials) {
        const std::byte* w = row + b * kStride;
        const std::byte* a = xq + b * kStride;
        low = add_four_dot(low, w, a);
        high = add_four_dot(high, w + 4 * kStride, a + 4 * kStride);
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
        partial = std::fma(static_cast<float>(vaddvq_s32(block_sum_dot(w, a))),
                           f16_to_f32(dw) * f16_to_f32(da), partial);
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

const std::uint8_t* as_u8(const std::byte* p) { return reinterpret_cast<const std::uint8_t*>(p); }
const std::int8_t* as_s8(const std::byte* p) { return reinterpret_cast<const std::int8_t*>(p); }

float load_half(const std::byte* p) {
    std::uint16_t h = 0;
    std::memcpy(&h, p, sizeof h);
    return f16_to_f32(h);
}

float load_float(const std::byte* p) {
    float f = 0.0F;
    std::memcpy(&f, p, sizeof f);
    return f;
}

// sum += scale * (16-bit lanes), exactly.
int32x4_t add_scaled(int32x4_t sum, int16x8_t lanes, std::int16_t scale) {
    return vmlal_high_n_s16(vmlal_n_s16(sum, vget_low_s16(lanes), scale), lanes, scale);
}

// Eight 16-bit lanes of two products each. The callers keep a value's magnitude at most 32, so
// the products (and, for Q4_K, four of them) fit.
int16x8_t products(int8x16_t q, int8x16_t x) {
    return vmlal_high_s8(vmull_s8(vget_low_s8(q), vget_low_s8(x)), q, x);
}

// The exact integer sums of one Q4_K superblock against one Q8_K: the values weighted by their
// sub-block's scale, and the mins against the activation's sums of 16.
struct KSums {
    std::int32_t values = 0;
    std::int32_t mins = 0;
};

KSums sums_q4_k(const std::byte* w, const std::byte* x) {
    const std::uint8_t* qs = as_u8(w + offsetof(BlockQ4_K, qs));
    const std::int8_t* xs = as_s8(x + offsetof(BlockQ8_K, qs));
    const KScales k = k_scales(as_u8(w + offsetof(BlockQ4_K, scales)));
    const uint8x16_t nibble = vdupq_n_u8(0x0F);
    int32x4_t values = vdupq_n_s32(0);
    for (std::size_t c = 0; c < 4; ++c) {
        const uint8x16_t b0 = vld1q_u8(qs + 32 * c);
        const uint8x16_t b1 = vld1q_u8(qs + 32 * c + 16);
        const std::int8_t* v = xs + 64 * c;
        // Four products of at most 15 * 128 a lane.
        int16x8_t low = products(vreinterpretq_s8_u8(vandq_u8(b0, nibble)), vld1q_s8(v));
        low = vaddq_s16(low, products(vreinterpretq_s8_u8(vandq_u8(b1, nibble)), vld1q_s8(v + 16)));
        int16x8_t high = products(vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), vld1q_s8(v + 32));
        high = vaddq_s16(high, products(vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), vld1q_s8(v + 48)));
        values = add_scaled(values, low, k.scale[2 * c]);
        values = add_scaled(values, high, k.scale[2 * c + 1]);
    }
    const auto* bsums = reinterpret_cast<const std::int16_t*>(x + offsetof(BlockQ8_K, bsums));
    const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(k.min.data())));
    int32x4_t min_sum = vmulq_s32(vmovl_s16(vget_low_s16(mins)), vpaddlq_s16(vld1q_s16(bsums)));
    min_sum = vmlaq_s32(min_sum, vmovl_high_s16(mins), vpaddlq_s16(vld1q_s16(bsums + 8)));
    return {vaddvq_s32(values), vaddvq_s32(min_sum)};
}

std::int32_t sum_q6_k(const std::byte* w, const std::byte* x) {
    const std::uint8_t* ql = as_u8(w + offsetof(BlockQ6_K, ql));
    const std::uint8_t* qh = as_u8(w + offsetof(BlockQ6_K, qh));
    const std::int8_t* scale = as_s8(w + offsetof(BlockQ6_K, scales));
    const std::int8_t* xs = as_s8(x + offsetof(BlockQ8_K, qs));
    const uint8x16_t nibble = vdupq_n_u8(0x0F);
    const uint8x16_t top = vdupq_n_u8(0x30);
    const int8x16_t offset = vdupq_n_s8(32);
    int32x4_t sum = vdupq_n_s32(0);
    for (std::size_t n = 0; n < 2; ++n) {
        for (std::size_t h = 0; h < 2; ++h) {
            const uint8x16_t a = vld1q_u8(ql + 64 * n + 16 * h);
            const uint8x16_t b = vld1q_u8(ql + 64 * n + 32 + 16 * h);
            const uint8x16_t hi = vld1q_u8(qh + 32 * n + 16 * h);
            const uint8x16_t q0 = vorrq_u8(vandq_u8(a, nibble), vandq_u8(vshlq_n_u8(hi, 4), top));
            const uint8x16_t q1 = vorrq_u8(vandq_u8(b, nibble), vandq_u8(vshlq_n_u8(hi, 2), top));
            const uint8x16_t q2 = vorrq_u8(vshrq_n_u8(a, 4), vandq_u8(hi, top));
            const uint8x16_t q3 = vorrq_u8(vshrq_n_u8(b, 4), vandq_u8(vshrq_n_u8(hi, 2), top));
            const std::int8_t* v = xs + 128 * n + 16 * h;
            const std::int8_t* s = scale + 8 * n + h;
            // Two products of at most 32 * 128 a lane.
            const auto add = [&](uint8x16_t q, std::size_t i) {
                const int8x16_t value = vsubq_s8(vreinterpretq_s8_u8(q), offset);
                sum = add_scaled(sum, products(value, vld1q_s8(v + 32 * i)), s[2 * i]);
            };
            add(q0, 0);
            add(q1, 1);
            add(q2, 2);
            add(q3, 3);
        }
    }
    return vaddvq_s32(sum);
}

TUNVORD_NEON_DOT KSums sums_q4_k_dot(const std::byte* w, const std::byte* x) {
    const std::uint8_t* qs = as_u8(w + offsetof(BlockQ4_K, qs));
    const std::int8_t* xs = as_s8(x + offsetof(BlockQ8_K, qs));
    const KScales k = k_scales(as_u8(w + offsetof(BlockQ4_K, scales)));
    const uint8x16_t nibble = vdupq_n_u8(0x0F);
    int32x4_t values = vdupq_n_s32(0);
    for (std::size_t c = 0; c < 4; ++c) {
        const uint8x16_t b0 = vld1q_u8(qs + 32 * c);
        const uint8x16_t b1 = vld1q_u8(qs + 32 * c + 16);
        const std::int8_t* v = xs + 64 * c;
        int32x4_t low = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b0, nibble)), vld1q_s8(v));
        low = vdotq_s32(low, vreinterpretq_s8_u8(vandq_u8(b1, nibble)), vld1q_s8(v + 16));
        int32x4_t high = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), vld1q_s8(v + 32));
        high = vdotq_s32(high, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), vld1q_s8(v + 48));
        values = vmlaq_n_s32(values, low, k.scale[2 * c]);
        values = vmlaq_n_s32(values, high, k.scale[2 * c + 1]);
    }
    const auto* bsums = reinterpret_cast<const std::int16_t*>(x + offsetof(BlockQ8_K, bsums));
    const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(k.min.data())));
    int32x4_t min_sum = vmulq_s32(vmovl_s16(vget_low_s16(mins)), vpaddlq_s16(vld1q_s16(bsums)));
    min_sum = vmlaq_s32(min_sum, vmovl_high_s16(mins), vpaddlq_s16(vld1q_s16(bsums + 8)));
    return {vaddvq_s32(values), vaddvq_s32(min_sum)};
}

TUNVORD_NEON_DOT std::int32_t sum_q6_k_dot(const std::byte* w, const std::byte* x) {
    const std::uint8_t* ql = as_u8(w + offsetof(BlockQ6_K, ql));
    const std::uint8_t* qh = as_u8(w + offsetof(BlockQ6_K, qh));
    const std::int8_t* scale = as_s8(w + offsetof(BlockQ6_K, scales));
    const std::int8_t* xs = as_s8(x + offsetof(BlockQ8_K, qs));
    const uint8x16_t nibble = vdupq_n_u8(0x0F);
    const uint8x16_t top = vdupq_n_u8(0x30);
    const int8x16_t offset = vdupq_n_s8(32);
    int32x4_t sum = vdupq_n_s32(0);
    for (std::size_t n = 0; n < 2; ++n) {
        for (std::size_t h = 0; h < 2; ++h) {
            const uint8x16_t a = vld1q_u8(ql + 64 * n + 16 * h);
            const uint8x16_t b = vld1q_u8(ql + 64 * n + 32 + 16 * h);
            const uint8x16_t hi = vld1q_u8(qh + 32 * n + 16 * h);
            const uint8x16_t q0 = vorrq_u8(vandq_u8(a, nibble), vandq_u8(vshlq_n_u8(hi, 4), top));
            const uint8x16_t q1 = vorrq_u8(vandq_u8(b, nibble), vandq_u8(vshlq_n_u8(hi, 2), top));
            const uint8x16_t q2 = vorrq_u8(vshrq_n_u8(a, 4), vandq_u8(hi, top));
            const uint8x16_t q3 = vorrq_u8(vshrq_n_u8(b, 4), vandq_u8(vshrq_n_u8(hi, 2), top));
            const std::int8_t* v = xs + 128 * n + 16 * h;
            const std::int8_t* s = scale + 8 * n + h;
            const auto add = [&](uint8x16_t q, std::size_t i) TUNVORD_NEON_DOT {
                const int8x16_t value = vsubq_s8(vreinterpretq_s8_u8(q), offset);
                sum = vmlaq_n_s32(sum, vdotq_s32(vdupq_n_s32(0), value, vld1q_s8(v + 32 * i)), s[2 * i]);
            };
            add(q0, 0);
            add(q1, 1);
            add(q2, 2);
            add(q3, 3);
        }
    }
    return vaddvq_s32(sum);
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

void q4_k_rows_neon(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols, float* y,
                    std::size_t rows) {
    for (std::size_t r = 0; r < rows; ++r) {
        Partials p{};
        for (std::size_t b = 0; b < cols / kQK_K; ++b) {
            const std::byte* block = w + r * stride + b * sizeof(BlockQ4_K);
            const std::byte* x = xq + b * sizeof(BlockQ8_K);
            const KSums sums = sums_q4_k(block, x);
            const float d = load_float(x + offsetof(BlockQ8_K, d));
            float& partial = p[b % kPartials];
            partial = std::fma(static_cast<float>(sums.values), load_half(block + offsetof(BlockQ4_K, d)) * d,
                               partial);
            partial = std::fma(-static_cast<float>(sums.mins),
                               load_half(block + offsetof(BlockQ4_K, dmin)) * d, partial);
        }
        y[r] = combine_partials(p);
    }
}

void q6_k_rows_neon(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols, float* y,
                    std::size_t rows) {
    for (std::size_t r = 0; r < rows; ++r) {
        Partials p{};
        for (std::size_t b = 0; b < cols / kQK_K; ++b) {
            const std::byte* block = w + r * stride + b * sizeof(BlockQ6_K);
            const std::byte* x = xq + b * sizeof(BlockQ8_K);
            float& partial = p[b % kPartials];
            partial = std::fma(
                static_cast<float>(sum_q6_k(block, x)),
                load_half(block + offsetof(BlockQ6_K, d)) * load_float(x + offsetof(BlockQ8_K, d)), partial);
        }
        y[r] = combine_partials(p);
    }
}

float dot_f32_neon(const float* q, const float* k, std::size_t n) {
    float32x4_t low = vdupq_n_f32(0.0F);
    float32x4_t high = vdupq_n_f32(0.0F);
    std::size_t i = 0;
    for (; i + kPartials <= n; i += kPartials) {
        low = vfmaq_f32(low, vld1q_f32(q + i), vld1q_f32(k + i));
        high = vfmaq_f32(high, vld1q_f32(q + i + 4), vld1q_f32(k + i + 4));
    }
    Partials p{};
    vst1q_f32(p.data(), low);
    vst1q_f32(p.data() + 4, high);
    for (; i < n; ++i) {
        p[i % kPartials] = std::fma(q[i], k[i], p[i % kPartials]);
    }
    return combine_partials(p);
}

void add_f32_neon(float weight, const float* v, float* acc, std::size_t n) {
    const float32x4_t w = vdupq_n_f32(weight);
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(acc + i, vfmaq_f32(vld1q_f32(acc + i), w, vld1q_f32(v + i)));
    }
    for (; i < n; ++i) {
        acc[i] = std::fma(weight, v[i], acc[i]);
    }
}

float dot_f16_neon(const float* q, const std::uint16_t* k, std::size_t n) {
    float32x4_t low = vdupq_n_f32(0.0F);
    float32x4_t high = vdupq_n_f32(0.0F);
    std::size_t i = 0;
    for (; i + kPartials <= n; i += kPartials) {
        low = vfmaq_f32(low, vld1q_f32(q + i), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k + i))));
        high = vfmaq_f32(high, vld1q_f32(q + i + 4), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k + i + 4))));
    }
    Partials p{};
    vst1q_f32(p.data(), low);
    vst1q_f32(p.data() + 4, high);
    for (; i < n; ++i) {
        p[i % kPartials] = std::fma(q[i], f16_to_f32(k[i]), p[i % kPartials]);
    }
    return combine_partials(p);
}

void add_f16_neon(float weight, const std::uint16_t* v, float* acc, std::size_t n) {
    const float32x4_t w = vdupq_n_f32(weight);
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(acc + i,
                  vfmaq_f32(vld1q_f32(acc + i), w, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v + i)))));
    }
    for (; i < n; ++i) {
        acc[i] = std::fma(weight, f16_to_f32(v[i]), acc[i]);
    }
}

TUNVORD_NEON_DOT void q8_0_rows_neon_dot(const std::byte* w, std::size_t stride, const std::byte* xq,
                                         std::size_t cols, float* y, std::size_t rows) {
    for (std::size_t r = 0; r < rows; ++r) {
        y[r] = dot_q8_0_dot(w + r * stride, xq, cols);
    }
}

TUNVORD_NEON_DOT void q4_k_rows_neon_dot(const std::byte* w, std::size_t stride, const std::byte* xq,
                                         std::size_t cols, float* y, std::size_t rows) {
    for (std::size_t r = 0; r < rows; ++r) {
        Partials p{};
        for (std::size_t b = 0; b < cols / kQK_K; ++b) {
            const std::byte* block = w + r * stride + b * sizeof(BlockQ4_K);
            const std::byte* x = xq + b * sizeof(BlockQ8_K);
            const KSums sums = sums_q4_k_dot(block, x);
            const float d = load_float(x + offsetof(BlockQ8_K, d));
            float& partial = p[b % kPartials];
            partial = std::fma(static_cast<float>(sums.values), load_half(block + offsetof(BlockQ4_K, d)) * d,
                               partial);
            partial = std::fma(-static_cast<float>(sums.mins),
                               load_half(block + offsetof(BlockQ4_K, dmin)) * d, partial);
        }
        y[r] = combine_partials(p);
    }
}

TUNVORD_NEON_DOT void q6_k_rows_neon_dot(const std::byte* w, std::size_t stride, const std::byte* xq,
                                         std::size_t cols, float* y, std::size_t rows) {
    for (std::size_t r = 0; r < rows; ++r) {
        Partials p{};
        for (std::size_t b = 0; b < cols / kQK_K; ++b) {
            const std::byte* block = w + r * stride + b * sizeof(BlockQ6_K);
            const std::byte* x = xq + b * sizeof(BlockQ8_K);
            float& partial = p[b % kPartials];
            partial = std::fma(
                static_cast<float>(sum_q6_k_dot(block, x)),
                load_half(block + offsetof(BlockQ6_K, d)) * load_float(x + offsetof(BlockQ8_K, d)), partial);
        }
        y[r] = combine_partials(p);
    }
}

}  // namespace tunvord::kernels
#endif
