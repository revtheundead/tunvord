#include "tunvord/kernels/numerics.hpp"

#include <bit>
#include <cmath>
#include <limits>

namespace tunvord::kernels {

float combine_partials(Partials p) noexcept {
    for (std::size_t half = kPartials / 2; half > 0; half /= 2) {
        for (std::size_t i = 0; i < half; ++i) {
            p[i] += p[i + half];
        }
    }
    return p[0];
}

float f16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    const std::uint32_t exponent = (h >> 10) & 0x1FU;
    const std::uint32_t mantissa = h & 0x3FFU;
    if (exponent == 0x1F) {  // infinity or NaN
        return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13));
    }
    if (exponent != 0) {  // normal: rebias the exponent from 15 to 127
        return std::bit_cast<float>(sign | ((exponent + 112) << 23) | (mantissa << 13));
    }
    // Zero or subnormal: mantissa * 2^-24, exact in float.
    const float magnitude = static_cast<float>(mantissa) * 0x1p-24F;
    return sign != 0 ? -magnitude : magnitude;
}

std::uint16_t f32_to_f16(float f) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(f);
    const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
    const std::uint32_t magnitude = bits & 0x7FFFFFFFU;
    if (magnitude > 0x7F800000U) {  // NaN: keep it quiet and NaN
        return static_cast<std::uint16_t>(sign | 0x7E00U);
    }
    if (magnitude >= 0x477FF000U) {  // rounds to at least 65520: infinity
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (magnitude < 0x38800000U) {  // below the smallest normal half (2^-14): subnormal or zero
        // Scale so the half's subnormal step (2^-24) is 1, and round to nearest even.
        const float scaled = std::bit_cast<float>(magnitude) * 0x1p24F;
        return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(std::nearbyint(scaled)));
    }
    // Normal: drop 13 mantissa bits with round-half-even, then rebias the exponent.
    const std::uint32_t round = 0xFFFU + ((magnitude >> 13) & 1U);
    const std::uint32_t rounded = (magnitude + round) >> 13;
    return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(rounded - (112U << 10)));
}

float bf16_to_f32(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

float exp_f32(float x) noexcept {
    // Past these, e^x is infinite or below half the smallest subnormal.
    constexpr float kOverflow = 88.72283935546875F;
    constexpr float kUnderflow = -104.0F;
    if (std::isnan(x)) {
        return x;
    }
    if (x > kOverflow) {
        return std::numeric_limits<float>::infinity();
    }
    if (x < kUnderflow) {
        return 0.0F;
    }
    // x = n ln2 + r with |r| <= ln2 / 2. ln 2 is split in two so n * kLn2Hi is exact.
    constexpr float kLog2e = 1.44269504088896341F;
    constexpr float kLn2Hi = 0.693145751953125F;
    constexpr float kLn2Lo = 1.42860682030941723212e-6F;
    const float n = std::nearbyint(x * kLog2e);
    float r = std::fma(n, -kLn2Hi, x);
    r = std::fma(n, -kLn2Lo, r);
    // e^r by its Taylor series to r^7, Horner's rule. The r^8 term is under 0.05 ulp here.
    float p = 1.0F / 5040.0F;
    p = std::fma(p, r, 1.0F / 720.0F);
    p = std::fma(p, r, 1.0F / 120.0F);
    p = std::fma(p, r, 1.0F / 24.0F);
    p = std::fma(p, r, 1.0F / 6.0F);
    p = std::fma(p, r, 0.5F);
    p = std::fma(p, r, 1.0F);
    p = std::fma(p, r, 1.0F);
    // Multiply by 2^n as 2^a * 2^b, each a normal float, so n down to -150 and up to 128 work.
    const int ni = static_cast<int>(n);
    const int a = ni / 2;
    const int b = ni - a;
    const auto pow2 = [](int e) { return std::bit_cast<float>(static_cast<std::uint32_t>(e + 127) << 23); };
    return p * pow2(a) * pow2(b);
}

float silu(float x) noexcept { return x / (1.0F + exp_f32(-x)); }

}  // namespace tunvord::kernels
