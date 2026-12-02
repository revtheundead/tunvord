// PERF(results/kernels-avx2.md): q8_0_rows_avx2
// PERF(results/kernels-avx2.md): bf16_rows_avx2
//
// AVX2 with FMA and F16C. Compiled into every x86-64 build by target attributes, and called only
// where isa.cpp found the CPU has them.
#if defined(__x86_64__)
#include <immintrin.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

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

}  // namespace tunvord::kernels
#endif
