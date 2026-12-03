// PERF(results/kernels-avx2.md): q8_0_rows_avx2
// PERF(results/kernels-avx2.md): bf16_rows_avx2
// PERF(results/kernels-avx2.md): q4_k_rows_avx2
// PERF(results/kernels-avx2.md): q6_k_rows_avx2
// PERF(results/kernels-avx2.md): dot_f32_avx2
// PERF(results/kernels-avx2.md): dot_f16_avx2
// PERF(results/kernels-avx2.md): add_f32_avx2
// PERF(results/kernels-avx2.md): add_f16_avx2
//
// AVX2 with FMA and F16C. Compiled into every x86-64 build by target attributes, and called only
// where isa.cpp found the CPU has them.
#if defined(__x86_64__)
#include <immintrin.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "k_scales.hpp"
#include "tables.hpp"
#include "tunvord/kernels/blocks.hpp"
#include "tunvord/kernels/numerics.hpp"

#define TUNVORD_AVX2 __attribute__((target("avx2,fma,f16c")))

namespace tunvord::kernels {

namespace {

static_assert(kPartials == 8, "one register of eight partials");

constexpr std::size_t kStride = sizeof(BlockQ8_0);
constexpr std::size_t kValues = offsetof(BlockQ8_0, qs);

// Sixteen int8 products, exact, as eight int32 lanes of two products each.
TUNVORD_AVX2 __m256i products(const std::byte* w, const std::byte* a) {
    const __m256i wide_w = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w)));
    const __m256i wide_a = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)));
    return _mm256_madd_epi16(wide_w, wide_a);
}

// The exact integer dot product of one block, as eight lanes still to be added.
TUNVORD_AVX2 __m256i block_sum(const std::byte* w, const std::byte* a) {
    return _mm256_add_epi32(products(w + kValues, a + kValues), products(w + kValues + 16, a + kValues + 16));
}

// The half-precision scales of eight consecutive blocks, as floats (exact).
TUNVORD_AVX2 __m256 scales(const std::byte* blocks) {
    std::array<std::uint16_t, kPartials> d{};
    for (std::size_t i = 0; i < d.size(); ++i) {
        std::memcpy(&d[i], blocks + i * kStride, sizeof(std::uint16_t));
    }
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d.data())));
}

// Eight blocks' integer sums, block i in lane i.
TUNVORD_AVX2 __m256i eight_sums(const std::byte* w, const std::byte* a) {
    const auto two = [&](std::size_t i) TUNVORD_AVX2 {
        return _mm256_hadd_epi32(block_sum(w + i * kStride, a + i * kStride),
                                 block_sum(w + (i + 1) * kStride, a + (i + 1) * kStride));
    };
    // Each 128-bit half of `first` holds part of the sums of blocks 0 to 3; `second`, of 4 to 7.
    const __m256i first = _mm256_hadd_epi32(two(0), two(2));
    const __m256i second = _mm256_hadd_epi32(two(4), two(6));
    return _mm256_add_epi32(_mm256_permute2x128_si256(first, second, 0x20),
                            _mm256_permute2x128_si256(first, second, 0x31));
}

TUNVORD_AVX2 std::int32_t add_lanes(__m256i v) {
    std::array<std::int32_t, 8> lanes{};
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes.data()), v);
    std::int32_t sum = 0;
    for (const std::int32_t lane : lanes) {
        sum += lane;
    }
    return sum;
}

TUNVORD_AVX2 float dot_q8_0(const std::byte* row, const std::byte* xq, std::size_t cols) {
    const std::size_t blocks = cols / kQK;
    __m256 partials = _mm256_setzero_ps();
    std::size_t b = 0;
    for (; b + kPartials <= blocks; b += kPartials) {
        const std::byte* w = row + b * kStride;
        const std::byte* a = xq + b * kStride;
        partials = _mm256_fmadd_ps(_mm256_cvtepi32_ps(eight_sums(w, a)), _mm256_mul_ps(scales(w), scales(a)),
                                   partials);
    }
    Partials p{};
    _mm256_storeu_ps(p.data(), partials);
    for (; b < blocks; ++b) {
        const std::byte* w = row + b * kStride;
        const std::byte* a = xq + b * kStride;
        std::uint16_t dw = 0;
        std::uint16_t da = 0;
        std::memcpy(&dw, w, sizeof dw);
        std::memcpy(&da, a, sizeof da);
        float& partial = p[b % kPartials];
        partial = std::fma(static_cast<float>(add_lanes(block_sum(w, a))), f16_to_f32(dw) * f16_to_f32(da),
                           partial);
    }
    return combine_partials(p);
}

// Eight bf16 values as floats: the 16 bits are the float's top half.
TUNVORD_AVX2 __m256 load_bf16(const std::byte* p) {
    const __m128i halves = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(halves), 16));
}

// The last cols % 8 values, then the fixed tree.
TUNVORD_AVX2 float finish_bf16(__m256 partials, const std::byte* row, const float* x, std::size_t from,
                               std::size_t cols) {
    Partials p{};
    _mm256_storeu_ps(p.data(), partials);
    for (std::size_t i = from; i < cols; ++i) {
        std::uint16_t v = 0;
        std::memcpy(&v, row + 2 * i, sizeof v);
        p[i - from] = std::fma(bf16_to_f32(v), x[i], p[i - from]);
    }
    return combine_partials(p);
}

TUNVORD_AVX2 __m256i load256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

// partial += a * b, or partial -= a * b, as one FMA.
TUNVORD_AVX2 float fma_add(float a, float b, float partial) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(partial)));
}
TUNVORD_AVX2 float fma_sub(float a, float b, float partial) {
    return _mm_cvtss_f32(_mm_fnmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(partial)));
}

TUNVORD_AVX2 float half(std::uint16_t h) { return _cvtsh_ss(h); }

// The exact integer sums of one Q4_K superblock against one Q8_K: the values weighted by their
// sub-block's scale, and the mins against the activation's sums of 16. Nibbles are at most 15 and
// activations at least -128, so two products fit in 16 bits.
struct KSums {
    std::int32_t values = 0;
    std::int32_t mins = 0;
};

TUNVORD_AVX2 KSums sums_q4_k(const std::byte* w, const std::byte* x) {
    const auto* qs = reinterpret_cast<const std::uint8_t*>(w + offsetof(BlockQ4_K, qs));
    const std::byte* xs = x + offsetof(BlockQ8_K, qs);
    const KScales k = k_scales(reinterpret_cast<const std::uint8_t*>(w + offsetof(BlockQ4_K, scales)));
    const __m256i nibble = _mm256_set1_epi8(0x0F);
    __m256i values = _mm256_setzero_si256();
    for (std::size_t c = 0; c < 4; ++c) {
        const __m256i bytes = load256(qs + 32 * c);
        const __m256i low = _mm256_and_si256(bytes, nibble);
        const __m256i high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nibble);
        const __m256i p0 = _mm256_maddubs_epi16(low, load256(xs + 64 * c));
        const __m256i p1 = _mm256_maddubs_epi16(high, load256(xs + 64 * c + 32));
        values = _mm256_add_epi32(values, _mm256_madd_epi16(p0, _mm256_set1_epi16(k.scale[2 * c])));
        values = _mm256_add_epi32(values, _mm256_madd_epi16(p1, _mm256_set1_epi16(k.scale[2 * c + 1])));
    }
    // Each min counts for two sums: min * (a + b), as min * a + min * b.
    const __m128i eight = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(k.min.data()));
    const __m256i mins = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(eight, eight));
    const __m256i bsums = load256(x + offsetof(BlockQ8_K, bsums));
    return {add_lanes(values), add_lanes(_mm256_madd_epi16(mins, bsums))};
}

// Adds one 32-value run of unsigned 6-bit values, less 32, times the activations, with one scale
// for each half. Two products differ from zero by at most 2 * 32 * 128, so they fit in 16 bits.
TUNVORD_AVX2 __m256i add_q6(__m256i sum, __m256i six, const std::byte* x, const std::int8_t* scale) {
    const __m256i xs = load256(x);
    const __m256i p =
        _mm256_sub_epi16(_mm256_maddubs_epi16(six, xs), _mm256_maddubs_epi16(_mm256_set1_epi8(32), xs));
    const __m256i s = _mm256_set_m128i(_mm_set1_epi16(scale[1]), _mm_set1_epi16(scale[0]));
    return _mm256_add_epi32(sum, _mm256_madd_epi16(p, s));
}

TUNVORD_AVX2 std::int32_t sum_q6_k(const std::byte* w, const std::byte* x) {
    const std::byte* ql = w + offsetof(BlockQ6_K, ql);
    const std::byte* qh = w + offsetof(BlockQ6_K, qh);
    const auto* scale = reinterpret_cast<const std::int8_t*>(w + offsetof(BlockQ6_K, scales));
    const std::byte* xs = x + offsetof(BlockQ8_K, qs);
    const __m256i nibble = _mm256_set1_epi8(0x0F);
    const __m256i top = _mm256_set1_epi8(0x30);
    __m256i sum = _mm256_setzero_si256();
    for (std::size_t n = 0; n < 2; ++n) {
        const __m256i a = load256(ql + 64 * n);
        const __m256i b = load256(ql + 64 * n + 32);
        const __m256i hi = load256(qh + 32 * n);
        const __m256i q0 =
            _mm256_or_si256(_mm256_and_si256(a, nibble), _mm256_and_si256(_mm256_slli_epi16(hi, 4), top));
        const __m256i q1 =
            _mm256_or_si256(_mm256_and_si256(b, nibble), _mm256_and_si256(_mm256_slli_epi16(hi, 2), top));
        const __m256i q2 =
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), nibble), _mm256_and_si256(hi, top));
        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), nibble),
                                           _mm256_and_si256(_mm256_srli_epi16(hi, 2), top));
        const std::byte* v = xs + 128 * n;
        const std::int8_t* s = scale + 8 * n;
        sum = add_q6(sum, q0, v, s);
        sum = add_q6(sum, q1, v + 32, s + 2);
        sum = add_q6(sum, q2, v + 64, s + 4);
        sum = add_q6(sum, q3, v + 96, s + 6);
    }
    return add_lanes(sum);
}

// The activation scale of a Q8_K superblock.
TUNVORD_AVX2 float activation_scale(const std::byte* x) {
    float d = 0.0F;
    std::memcpy(&d, x + offsetof(BlockQ8_K, d), sizeof d);
    return d;
}

TUNVORD_AVX2 std::uint16_t load_half(const std::byte* p) {
    std::uint16_t h = 0;
    std::memcpy(&h, p, sizeof h);
    return h;
}

}  // namespace

TUNVORD_AVX2 void q8_0_rows_avx2(const std::byte* w, std::size_t stride, const std::byte* xq,
                                 std::size_t cols, float* y, std::size_t rows) {
    for (std::size_t r = 0; r < rows; ++r) {
        y[r] = dot_q8_0(w + r * stride, xq, cols);
    }
}

// Each row has one register of partials, so one row alone would wait on every FMA. Four rows are
// run side by side; they are independent, so each keeps its own order.
TUNVORD_AVX2 void bf16_rows_avx2(const std::byte* w, std::size_t stride, const float* x, std::size_t cols,
                                 float* y, std::size_t rows) {
    const std::size_t whole = cols / kPartials * kPartials;
    std::size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const std::byte* r0 = w + r * stride;
        const std::byte* r1 = r0 + stride;
        const std::byte* r2 = r1 + stride;
        const std::byte* r3 = r2 + stride;
        __m256 p0 = _mm256_setzero_ps();
        __m256 p1 = _mm256_setzero_ps();
        __m256 p2 = _mm256_setzero_ps();
        __m256 p3 = _mm256_setzero_ps();
        for (std::size_t i = 0; i < whole; i += kPartials) {
            const __m256 xs = _mm256_loadu_ps(x + i);
            p0 = _mm256_fmadd_ps(load_bf16(r0 + 2 * i), xs, p0);
            p1 = _mm256_fmadd_ps(load_bf16(r1 + 2 * i), xs, p1);
            p2 = _mm256_fmadd_ps(load_bf16(r2 + 2 * i), xs, p2);
            p3 = _mm256_fmadd_ps(load_bf16(r3 + 2 * i), xs, p3);
        }
        y[r] = finish_bf16(p0, r0, x, whole, cols);
        y[r + 1] = finish_bf16(p1, r1, x, whole, cols);
        y[r + 2] = finish_bf16(p2, r2, x, whole, cols);
        y[r + 3] = finish_bf16(p3, r3, x, whole, cols);
    }
    for (; r < rows; ++r) {
        const std::byte* row = w + r * stride;
        __m256 p = _mm256_setzero_ps();
        for (std::size_t i = 0; i < whole; i += kPartials) {
            p = _mm256_fmadd_ps(load_bf16(row + 2 * i), _mm256_loadu_ps(x + i), p);
        }
        y[r] = finish_bf16(p, row, x, whole, cols);
    }
}

TUNVORD_AVX2 void q4_k_rows_avx2(const std::byte* w, std::size_t stride, const std::byte* xq,
                                 std::size_t cols, float* y, std::size_t rows) {
    for (std::size_t r = 0; r < rows; ++r) {
        Partials p{};
        for (std::size_t b = 0; b < cols / kQK_K; ++b) {
            const std::byte* block = w + r * stride + b * sizeof(BlockQ4_K);
            const std::byte* x = xq + b * sizeof(BlockQ8_K);
            const KSums sums = sums_q4_k(block, x);
            const float d = activation_scale(x);
            float& partial = p[b % kPartials];
            partial = fma_add(static_cast<float>(sums.values),
                              half(load_half(block + offsetof(BlockQ4_K, d))) * d, partial);
            partial = fma_sub(static_cast<float>(sums.mins),
                              half(load_half(block + offsetof(BlockQ4_K, dmin))) * d, partial);
        }
        y[r] = combine_partials(p);
    }
}

TUNVORD_AVX2 void q6_k_rows_avx2(const std::byte* w, std::size_t stride, const std::byte* xq,
                                 std::size_t cols, float* y, std::size_t rows) {
    for (std::size_t r = 0; r < rows; ++r) {
        Partials p{};
        for (std::size_t b = 0; b < cols / kQK_K; ++b) {
            const std::byte* block = w + r * stride + b * sizeof(BlockQ6_K);
            const std::byte* x = xq + b * sizeof(BlockQ8_K);
            float& partial = p[b % kPartials];
            partial = fma_add(static_cast<float>(sum_q6_k(block, x)),
                              half(load_half(block + offsetof(BlockQ6_K, d))) * activation_scale(x), partial);
        }
        y[r] = combine_partials(p);
    }
}

TUNVORD_AVX2 float dot_f32_avx2(const float* q, const float* k, std::size_t n) {
    __m256 sum = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + kPartials <= n; i += kPartials) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), _mm256_loadu_ps(k + i), sum);
    }
    Partials p{};
    _mm256_storeu_ps(p.data(), sum);
    for (; i < n; ++i) {
        p[i % kPartials] = std::fma(q[i], k[i], p[i % kPartials]);
    }
    return combine_partials(p);
}

TUNVORD_AVX2 void add_f32_avx2(float weight, const float* v, float* acc, std::size_t n) {
    const __m256 w = _mm256_set1_ps(weight);
    std::size_t i = 0;
    for (; i + kPartials <= n; i += kPartials) {
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(w, _mm256_loadu_ps(v + i), _mm256_loadu_ps(acc + i)));
    }
    for (; i < n; ++i) {
        acc[i] = std::fma(weight, v[i], acc[i]);
    }
}

TUNVORD_AVX2 float dot_f16_avx2(const float* q, const std::uint16_t* k, std::size_t n) {
    __m256 sum = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + kPartials <= n; i += kPartials) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(q + i),
                              _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k + i))), sum);
    }
    Partials p{};
    _mm256_storeu_ps(p.data(), sum);
    for (; i < n; ++i) {
        p[i % kPartials] = std::fma(q[i], f16_to_f32(k[i]), p[i % kPartials]);
    }
    return combine_partials(p);
}

TUNVORD_AVX2 void add_f16_avx2(float weight, const std::uint16_t* v, float* acc, std::size_t n) {
    const __m256 w = _mm256_set1_ps(weight);
    std::size_t i = 0;
    for (; i + kPartials <= n; i += kPartials) {
        _mm256_storeu_ps(
            acc + i,
            _mm256_fmadd_ps(w, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i))),
                            _mm256_loadu_ps(acc + i)));
    }
    for (; i < n; ++i) {
        acc[i] = std::fma(weight, f16_to_f32(v[i]), acc[i]);
    }
}

}  // namespace tunvord::kernels
#endif
