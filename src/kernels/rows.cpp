// Row kernels: decoding weight rows, quantising activations, and dot products.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "tables.hpp"
#include "tunvord/kernels/blocks.hpp"
#include "tunvord/kernels/kernels.hpp"

namespace tunvord::kernels {

namespace {

template <typename Block>
Block load(const std::byte* p) {
    Block b;
    std::memcpy(&b, p, sizeof(Block));
    return b;
}

std::uint16_t load_u16(const std::byte* p) {
    std::uint16_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

float load_f32(const std::byte* p) {
    float v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

// The unsigned 4- or 5-bit values of a Q4_K or Q5_K superblock, in value order.
using KQuants = std::array<std::uint8_t, kQK_K>;

KQuants unpack(const BlockQ4_K& b) {
    KQuants q{};
    for (std::size_t c = 0; c < 4; ++c) {
        for (std::size_t l = 0; l < 32; ++l) {
            const std::uint8_t byte = b.qs[32 * c + l];
            q[64 * c + l] = byte & 0x0FU;
            q[64 * c + 32 + l] = byte >> 4;
        }
    }
    return q;
}

KQuants unpack(const BlockQ5_K& b) {
    KQuants q{};
    for (std::size_t c = 0; c < 4; ++c) {
        for (std::size_t l = 0; l < 32; ++l) {
            const std::uint8_t byte = b.qs[32 * c + l];
            const auto high_lo = static_cast<std::uint8_t>(((b.qh[l] >> (2 * c)) & 1U) << 4);
            const auto high_hi = static_cast<std::uint8_t>(((b.qh[l] >> (2 * c + 1)) & 1U) << 4);
            q[64 * c + l] = static_cast<std::uint8_t>((byte & 0x0FU) | high_lo);
            q[64 * c + 32 + l] = static_cast<std::uint8_t>((byte >> 4) | high_hi);
        }
    }
    return q;
}

// The signed values (q - 32) of a Q6_K superblock, in value order. Each 128-value half n uses
// ql[64n..64n+63] and qh[32n..32n+31]: value 128n + 32k + l takes the low or high nibble of
// ql[64n + l] (k = 0, 2) or ql[64n + 32 + l] (k = 1, 3), and bits 2k, 2k+1 of qh[32n + l].
std::array<std::int8_t, kQK_K> unpack(const BlockQ6_K& b) {
    std::array<std::int8_t, kQK_K> q{};
    for (std::size_t n = 0; n < 2; ++n) {
        for (std::size_t l = 0; l < 32; ++l) {
            const std::uint8_t lo_a = b.ql[64 * n + l];
            const std::uint8_t lo_b = b.ql[64 * n + 32 + l];
            const std::uint8_t hi = b.qh[32 * n + l];
            const std::array<int, 4> six = {
                (lo_a & 0x0F) | ((hi & 0x03) << 4),
                (lo_b & 0x0F) | (((hi >> 2) & 0x03) << 4),
                (lo_a >> 4) | (((hi >> 4) & 0x03) << 4),
                (lo_b >> 4) | (((hi >> 6) & 0x03) << 4),
            };
            for (std::size_t k = 0; k < 4; ++k) {
                q[128 * n + 32 * k + l] = static_cast<std::int8_t>(six[k] - 32);
            }
        }
    }
    return q;
}

// Q4_K and Q5_K share their scales: dequantise as (d * scale) * q - dmin * min, per sub-block of 32.
template <typename Block>
void dequantize_k4(const Block& b, float* out) {
    const KQuants q = unpack(b);
    const float d = f16_to_f32(b.d);
    const float dmin = f16_to_f32(b.dmin);
    for (std::size_t s = 0; s < 8; ++s) {
        const ScaleMin sm = scale_min_k4(s, b.scales);
        const float scale = d * static_cast<float>(sm.scale);
        const float min = dmin * static_cast<float>(sm.min);
        for (std::size_t l = 0; l < 32; ++l) {
            const std::size_t i = 32 * s + l;
            out[i] = scale * static_cast<float>(q[i]) - min;
        }
    }
}

// Q4_K and Q5_K against Q8_K: integer sums per sub-block weighted by the scales, the mins applied
// to the activation block sums, then two FMAs into the superblock's partial.
template <typename Block>
void dot_k4(const Block& w, const BlockQ8_K& x, float& partial) {
    const KQuants q = unpack(w);
    std::int32_t sum_q = 0;
    std::int32_t sum_min = 0;
    for (std::size_t s = 0; s < 8; ++s) {
        const ScaleMin sm = scale_min_k4(s, w.scales);
        std::int32_t sub = 0;
        for (std::size_t l = 0; l < 32; ++l) {
            const std::size_t i = 32 * s + l;
            sub += static_cast<std::int32_t>(q[i]) * x.qs[i];
        }
        const std::size_t g = 2 * s;
        sum_q += static_cast<std::int32_t>(sm.scale) * sub;
        sum_min += static_cast<std::int32_t>(sm.min) * (x.bsums[g] + x.bsums[g + 1]);
    }
    partial = std::fma(static_cast<float>(sum_q), f16_to_f32(w.d) * x.d, partial);
    partial = std::fma(-static_cast<float>(sum_min), f16_to_f32(w.dmin) * x.d, partial);
}

template <typename Load>
float dot_float(Load value, const float* x, std::size_t cols) {
    Partials p{};
    for (std::size_t i = 0; i < cols; ++i) {
        float& partial = p[i % kPartials];
        partial = std::fma(value(i), x[i], partial);
    }
    return combine_partials(p);
}

// Quantises one block of n values to int8 with scale amax / 127, rounding half to even.
// Returns the scale.
float quantize_block(const float* x, std::int8_t* q, std::size_t n) {
    float amax = 0.0F;
    for (std::size_t i = 0; i < n; ++i) {
        amax = std::max(amax, std::fabs(x[i]));
    }
    const float d = amax / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    for (std::size_t i = 0; i < n; ++i) {
        const float v = std::clamp(std::nearbyint(x[i] * id), -127.0F, 127.0F);
        q[i] = static_cast<std::int8_t>(v);
    }
    return d;
}

}  // namespace

ScaleMin scale_min_k4(std::size_t j, const std::array<std::uint8_t, 12>& scales) noexcept {
    // Sub-blocks 0 to 3 keep their 6 bits in the low bits of bytes j and j + 4. Sub-blocks 4 to 7
    // keep their low 4 bits in byte j + 4 and their top 2 bits in the top of bytes j - 4 and j.
    const unsigned here = scales[j];
    const unsigned ahead = scales[j + 4];
    if (j < 4) {
        return {static_cast<std::uint8_t>(here & 63U), static_cast<std::uint8_t>(ahead & 63U)};
    }
    const unsigned behind = scales[j - 4];
    return {static_cast<std::uint8_t>((ahead & 0x0FU) | ((behind >> 6U) << 4U)),
            static_cast<std::uint8_t>((ahead >> 4U) | ((here >> 6U) << 4U))};
}

ActivationFormat activation_format(WeightType type) noexcept {
    switch (type) {
        case WeightType::q8_0:
        case WeightType::q4_0:
            return ActivationFormat::q8_0;
        case WeightType::q4_k:
        case WeightType::q5_k:
        case WeightType::q6_k:
            return ActivationFormat::q8_k;
        case WeightType::f32:
        case WeightType::f16:
        case WeightType::bf16:
            break;
    }
    return ActivationFormat::f32;
}

std::size_t block_values(WeightType type) noexcept {
    switch (type) {
        case WeightType::f32:
        case WeightType::f16:
        case WeightType::bf16:
            return 1;
        case WeightType::q8_0:
        case WeightType::q4_0:
            return kQK;
        case WeightType::q4_k:
        case WeightType::q5_k:
        case WeightType::q6_k:
            return kQK_K;
    }
    return 1;
}

std::size_t block_bytes(WeightType type) noexcept {
    switch (type) {
        case WeightType::f32:
            return 4;
        case WeightType::f16:
        case WeightType::bf16:
            return 2;
        case WeightType::q8_0:
            return sizeof(BlockQ8_0);
        case WeightType::q4_0:
            return sizeof(BlockQ4_0);
        case WeightType::q4_k:
            return sizeof(BlockQ4_K);
        case WeightType::q5_k:
            return sizeof(BlockQ5_K);
        case WeightType::q6_k:
            return sizeof(BlockQ6_K);
    }
    return 0;
}

std::size_t row_bytes(WeightType type, std::size_t cols) noexcept {
    return cols / block_values(type) * block_bytes(type);
}

void dequantize_row(WeightType type, const std::byte* row, std::span<float> out) {
    const std::size_t n = out.size();
    float* y = out.data();
    switch (type) {
        case WeightType::f32:
            for (std::size_t i = 0; i < n; ++i) {
                y[i] = load_f32(row + 4 * i);
            }
            return;
        case WeightType::f16:
            for (std::size_t i = 0; i < n; ++i) {
                y[i] = f16_to_f32(load_u16(row + 2 * i));
            }
            return;
        case WeightType::bf16:
            for (std::size_t i = 0; i < n; ++i) {
                y[i] = bf16_to_f32(load_u16(row + 2 * i));
            }
            return;
        case WeightType::q8_0:
            for (std::size_t b = 0; b < n / kQK; ++b, y += kQK) {
                const auto block = load<BlockQ8_0>(row + b * sizeof(BlockQ8_0));
                const float d = f16_to_f32(block.d);
                for (std::size_t i = 0; i < kQK; ++i) {
                    y[i] = static_cast<float>(block.qs[i]) * d;
                }
            }
            return;
        case WeightType::q4_0:
            for (std::size_t b = 0; b < n / kQK; ++b, y += kQK) {
                const auto block = load<BlockQ4_0>(row + b * sizeof(BlockQ4_0));
                const float d = f16_to_f32(block.d);
                for (std::size_t i = 0; i < kQK / 2; ++i) {
                    y[i] = d * static_cast<float>((block.qs[i] & 0x0F) - 8);
                    y[i + kQK / 2] = d * static_cast<float>((block.qs[i] >> 4) - 8);
                }
            }
            return;
        case WeightType::q4_k:
            for (std::size_t b = 0; b < n / kQK_K; ++b, y += kQK_K) {
                dequantize_k4(load<BlockQ4_K>(row + b * sizeof(BlockQ4_K)), y);
            }
            return;
        case WeightType::q5_k:
            for (std::size_t b = 0; b < n / kQK_K; ++b, y += kQK_K) {
                dequantize_k4(load<BlockQ5_K>(row + b * sizeof(BlockQ5_K)), y);
            }
            return;
        case WeightType::q6_k:
            for (std::size_t b = 0; b < n / kQK_K; ++b, y += kQK_K) {
                const auto block = load<BlockQ6_K>(row + b * sizeof(BlockQ6_K));
                const auto q = unpack(block);
                const float d = f16_to_f32(block.d);
                for (std::size_t i = 0; i < kQK_K; ++i) {
                    y[i] = (d * static_cast<float>(block.scales[i / 16])) * static_cast<float>(q[i]);
                }
            }
            return;
    }
}

std::size_t quantized_bytes(ActivationFormat format, std::size_t cols) noexcept {
    switch (format) {
        case ActivationFormat::f32:
            return 0;
        case ActivationFormat::q8_0:
            return cols / kQK * sizeof(BlockQ8_0);
        case ActivationFormat::q8_k:
            return cols / kQK_K * sizeof(BlockQ8_K);
    }
    return 0;
}

void quantize_activations(ActivationFormat format, std::span<const float> x, std::span<std::byte> out) {
    const float* v = x.data();
    switch (format) {
        case ActivationFormat::f32:
            return;
        case ActivationFormat::q8_0:
            for (std::size_t b = 0; b < x.size() / kQK; ++b) {
                BlockQ8_0 block{};
                block.d = f32_to_f16(quantize_block(v + b * kQK, block.qs.data(), kQK));
                std::memcpy(out.data() + b * sizeof(BlockQ8_0), &block, sizeof block);
            }
            return;
        case ActivationFormat::q8_k:
            for (std::size_t b = 0; b < x.size() / kQK_K; ++b) {
                BlockQ8_K block{};
                block.d = quantize_block(v + b * kQK_K, block.qs.data(), kQK_K);
                for (std::size_t g = 0; g < kQK_K / 16; ++g) {
                    int sum = 0;
                    for (std::size_t i = 0; i < 16; ++i) {
                        sum += block.qs[16 * g + i];
                    }
                    block.bsums[g] = static_cast<std::int16_t>(sum);
                }
                std::memcpy(out.data() + b * sizeof(BlockQ8_K), &block, sizeof block);
            }
            return;
    }
}

float dot_row(WeightType type, const std::byte* row, const float* x, const std::byte* xq, std::size_t cols) {
    switch (type) {
        case WeightType::f32:
            return dot_float([&](std::size_t i) { return load_f32(row + 4 * i); }, x, cols);
        case WeightType::f16:
            return dot_float([&](std::size_t i) { return f16_to_f32(load_u16(row + 2 * i)); }, x, cols);
        case WeightType::bf16:
            return dot_float([&](std::size_t i) { return bf16_to_f32(load_u16(row + 2 * i)); }, x, cols);
        case WeightType::q8_0:
        case WeightType::q4_0: {
            // Per block: an exact integer dot product, times the product of the two half-precision
            // scales (exact in float), into partial block % kPartials.
            Partials p{};
            for (std::size_t b = 0; b < cols / kQK; ++b) {
                const auto a = load<BlockQ8_0>(xq + b * sizeof(BlockQ8_0));
                std::int32_t sum = 0;
                float d = 0.0F;
                if (type == WeightType::q8_0) {
                    const auto w = load<BlockQ8_0>(row + b * sizeof(BlockQ8_0));
                    for (std::size_t i = 0; i < kQK; ++i) {
                        sum += static_cast<std::int32_t>(w.qs[i]) * a.qs[i];
                    }
                    d = f16_to_f32(w.d);
                } else {
                    const auto w = load<BlockQ4_0>(row + b * sizeof(BlockQ4_0));
                    for (std::size_t i = 0; i < kQK / 2; ++i) {
                        sum += ((w.qs[i] & 0x0F) - 8) * a.qs[i];
                        sum += ((w.qs[i] >> 4) - 8) * a.qs[i + kQK / 2];
                    }
                    d = f16_to_f32(w.d);
                }
                float& partial = p[b % kPartials];
                partial = std::fma(static_cast<float>(sum), d * f16_to_f32(a.d), partial);
            }
            return combine_partials(p);
        }
        case WeightType::q4_k:
        case WeightType::q5_k:
        case WeightType::q6_k: {
            Partials p{};
            for (std::size_t b = 0; b < cols / kQK_K; ++b) {
                const auto a = load<BlockQ8_K>(xq + b * sizeof(BlockQ8_K));
                float& partial = p[b % kPartials];
                if (type == WeightType::q4_k) {
                    dot_k4(load<BlockQ4_K>(row + b * sizeof(BlockQ4_K)), a, partial);
                } else if (type == WeightType::q5_k) {
                    dot_k4(load<BlockQ5_K>(row + b * sizeof(BlockQ5_K)), a, partial);
                } else {
                    const auto w = load<BlockQ6_K>(row + b * sizeof(BlockQ6_K));
                    const auto q = unpack(w);
                    std::int32_t sum = 0;
                    for (std::size_t i = 0; i < kQK_K; ++i) {
                        sum += static_cast<std::int32_t>(w.scales[i / 16]) * q[i] * a.qs[i];
                    }
                    partial = std::fma(static_cast<float>(sum), f16_to_f32(w.d) * a.d, partial);
                }
            }
            return combine_partials(p);
        }
    }
    return 0.0F;
}

void matvec_rows(const Matrix& w, const float* x, const std::byte* xq, float* y, std::size_t begin,
                 std::size_t end) {
    const std::size_t stride = row_bytes(w.type, w.cols);
    const Table& table = active_table();
    const QuantRows quant = w.type == WeightType::q8_0   ? table.q8_0_rows
                            : w.type == WeightType::q4_k ? table.q4_k_rows
                            : w.type == WeightType::q6_k ? table.q6_k_rows
                                                         : nullptr;
    if (quant != nullptr) {
        quant(w.data + begin * stride, stride, xq, w.cols, y + begin, end - begin);
        return;
    }
    if (w.type == WeightType::bf16 && table.bf16_rows != nullptr) {
        table.bf16_rows(w.data + begin * stride, stride, x, w.cols, y + begin, end - begin);
        return;
    }
    for (std::size_t r = begin; r < end; ++r) {
        y[r] = dot_row(w.type, w.data + r * stride, x, xq, w.cols);
    }
}

}  // namespace tunvord::kernels
