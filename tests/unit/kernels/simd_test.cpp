// Every SIMD kernel gives the same bits as its scalar reference. The kernels, checked through
// matvec_rows on each instruction set this CPU has: q8_0_rows_avx2, q8_0_rows_neon,
// bf16_rows_avx2, bf16_rows_neon, q4_k_rows_avx2, q4_k_rows_neon, q6_k_rows_avx2,
// q6_k_rows_neon, q8_0_rows_neon_dot, q4_k_rows_neon_dot, q6_k_rows_neon_dot. dot_row is always the
// scalar reference. Checked through attention: dot_f32_avx2, dot_f16_avx2, add_f32_avx2,
// add_f16_avx2, dot_f32_neon, dot_f16_neon, add_f32_neon, add_f16_neon.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#include "tunvord/kernels/blocks.hpp"
#include "tunvord/kernels/kernels.hpp"

namespace {

namespace k = tunvord::kernels;

// The instruction sets to test, and the one in use put back afterwards.
class Simd : public testing::Test {
  protected:
    void SetUp() override { before_ = k::active_isa(); }
    void TearDown() override { EXPECT_TRUE(k::set_isa(before_)); }

    static std::vector<k::Isa> isas() {
        std::vector<k::Isa> out;
        for (const k::Isa isa : {k::Isa::scalar, k::Isa::avx2, k::Isa::neon, k::Isa::neon_dot}) {
            if (k::set_isa(isa)) {
                out.push_back(isa);
            }
        }
        return out;
    }

  private:
    k::Isa before_ = k::Isa::scalar;
};

// Compares matvec_rows over every row, and over a range that starts past the first, with dot_row.
void expect_same_bits(const k::Matrix& m, const float* x, const std::byte* xq,
                      const std::vector<k::Isa>& isas, const std::string& what) {
    const std::size_t stride = k::row_bytes(m.type, m.cols);
    std::vector<float> want(m.rows);
    for (std::size_t r = 0; r < m.rows; ++r) {
        want[r] = k::dot_row(m.type, m.data + r * stride, x, xq, m.cols);
    }
    for (const k::Isa isa : isas) {
        ASSERT_TRUE(k::set_isa(isa));
        for (const std::size_t begin : {std::size_t{0}, m.rows / 2}) {
            std::vector<float> got(m.rows, 0.0F);
            k::matvec_rows(m, x, xq, got.data(), begin, m.rows);
            for (std::size_t r = begin; r < m.rows; ++r) {
                ASSERT_EQ(std::bit_cast<std::uint32_t>(got[r]), std::bit_cast<std::uint32_t>(want[r]))
                    << k::isa_name(isa) << ", " << what << ", row " << r << " from " << begin;
            }
        }
    }
}

template <typename Block>
std::vector<std::byte> bytes_of(const std::vector<Block>& blocks) {
    std::vector<std::byte> out(blocks.size() * sizeof(Block));
    std::memcpy(out.data(), blocks.data(), out.size());
    return out;
}

TEST_F(Simd, Q8_0MatchesScalarReference) {
    std::mt19937 rng(11);  // NOLINT(bugprone-random-generator-seed,cert-msc51-cpp): reproducible
    std::uniform_int_distribution<int> value(-128, 127);
    std::uniform_int_distribution<int> scale(1, 0x7BFF);  // every positive finite half
    for (std::size_t blocks = 1; blocks <= 40; ++blocks) {
        for (int round = 0; round < 50; ++round) {
            std::vector<k::BlockQ8_0> w(3 * blocks);
            std::vector<k::BlockQ8_0> a(blocks);
            for (auto* rows : {&w, &a}) {
                for (auto& block : *rows) {
                    // Round 0 is the largest sum there is; later rounds also take negative scales.
                    block.d = static_cast<std::uint16_t>(round == 0 ? 0x7BFF : scale(rng));
                    if (round % 2 == 1) {
                        block.d |= static_cast<std::uint16_t>((value(rng) & 1) << 15);
                    }
                    for (auto& q : block.qs) {
                        q = static_cast<std::int8_t>(round == 0 ? -128 : value(rng));
                    }
                }
            }
            const auto wb = bytes_of(w);
            const auto ab = bytes_of(a);
            expect_same_bits({k::WeightType::q8_0, wb.data(), 3, blocks * k::kQK}, nullptr, ab.data(), isas(),
                             std::to_string(blocks) + " blocks, round " + std::to_string(round));
        }
    }
}

// Magnitudes from 2^-40 to 2^40, so any other order of additions would give other bits, and every
// remainder of both the column count (by 8) and the row count (by 4).
TEST_F(Simd, Bf16MatchesScalarReference) {
    std::mt19937 rng(12);  // NOLINT(bugprone-random-generator-seed,cert-msc51-cpp): reproducible
    std::uniform_real_distribution<float> mantissa(-2.0F, 2.0F);
    std::uniform_int_distribution<int> exponent(-40, 40);
    std::uniform_int_distribution<int> any(0, 0xFFFF);
    for (std::size_t cols = 1; cols <= 70; ++cols) {
        for (std::size_t rows = 1; rows <= 9; ++rows) {
            std::vector<std::uint16_t> w(rows * cols);
            std::vector<float> x(cols);
            for (auto& v : w) {
                v = static_cast<std::uint16_t>(any(rng));
                if ((v & 0x7F80U) >= 0x6000U) {
                    v = static_cast<std::uint16_t>(v & ~0x4000U);  // keep sums finite; subnormals stay
                }
            }
            for (auto& v : x) {
                v = std::ldexp(mantissa(rng), exponent(rng));
            }
            std::vector<std::byte> wb(w.size() * 2);
            std::memcpy(wb.data(), w.data(), wb.size());
            expect_same_bits({k::WeightType::bf16, wb.data(), rows, cols}, x.data(), nullptr, isas(),
                             std::to_string(cols) + " cols, " + std::to_string(rows) + " rows");
        }
    }
}

// A Q8_K activation row. Extreme: every value -128, the largest sums there are.
std::vector<std::byte> q8_k_row(std::mt19937& rng, std::size_t blocks, bool extreme) {
    std::uniform_int_distribution<int> value(-128, 127);
    std::uniform_int_distribution<int> exponent(-30, 10);
    std::vector<k::BlockQ8_K> out(blocks);
    for (auto& block : out) {
        block.d = std::ldexp(1.0F + static_cast<float>(value(rng) + 128) / 300.0F, exponent(rng));
        for (std::size_t i = 0; i < k::kQK_K; ++i) {
            block.qs[i] = static_cast<std::int8_t>(extreme ? -128 : value(rng));
        }
        for (std::size_t g = 0; g < block.bsums.size(); ++g) {
            int sum = 0;
            for (std::size_t i = 0; i < 16; ++i) {
                sum += block.qs[16 * g + i];
            }
            block.bsums[g] = static_cast<std::int16_t>(sum);
        }
    }
    return bytes_of(out);
}

// Random bytes in every field, so every scale and value pattern turns up, and half-precision
// scales of either sign. Extreme rounds set every bit, or every scale to its largest magnitude.
template <typename Block>
std::vector<Block> k_blocks(std::mt19937& rng, std::size_t count, int round) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> scale(1, 0x7BFF);
    std::vector<Block> out(count);
    for (auto& block : out) {
        std::array<std::uint8_t, sizeof(Block)> raw{};
        for (auto& b : raw) {
            b = static_cast<std::uint8_t>(round == 0 ? 0xFF : round == 1 ? 0x00 : byte(rng));
        }
        std::memcpy(&block, raw.data(), sizeof(Block));
        if constexpr (requires { block.qh; }) {
            if (round <= 1) {
                block.scales.fill(round == 0 ? 127 : -128);
            }
        }
        const int sign = round % 2 == 1 ? (byte(rng) & 1) << 15 : 0;
        block.d = static_cast<std::uint16_t>(scale(rng) | sign);
        if constexpr (requires { block.dmin; }) {
            block.dmin = static_cast<std::uint16_t>(scale(rng));
        }
    }
    return out;
}

template <typename Block>
void expect_k_quant_matches(k::WeightType type, const std::vector<k::Isa>& isas) {
    std::mt19937 rng(13);  // NOLINT(bugprone-random-generator-seed,cert-msc51-cpp): reproducible
    for (std::size_t blocks = 1; blocks <= 20; ++blocks) {
        for (int round = 0; round < 50; ++round) {
            const auto wb = bytes_of(k_blocks<Block>(rng, 3 * blocks, round));
            const auto ab = q8_k_row(rng, blocks, round < 2);
            expect_same_bits({type, wb.data(), 3, blocks * k::kQK_K}, nullptr, ab.data(), isas,
                             std::to_string(blocks) + " blocks, round " + std::to_string(round));
        }
    }
}

TEST_F(Simd, Q4_KMatchesScalarReference) {
    expect_k_quant_matches<k::BlockQ4_K>(k::WeightType::q4_k, isas());
}

TEST_F(Simd, Q6_KMatchesScalarReference) {
    expect_k_quant_matches<k::BlockQ6_K>(k::WeightType::q6_k, isas());
}

// A whole attention head, against the scalar table, for every remainder of the head size by 8 and
// chunks both full and partial. Keys span many magnitudes, so another order of additions would show.
template <typename T>
void expect_attention_matches(const std::vector<k::Isa>& isas) {
    std::mt19937 rng(14);  // NOLINT(bugprone-random-generator-seed,cert-msc51-cpp): reproducible
    std::uniform_real_distribution<float> mantissa(-2.0F, 2.0F);
    std::uniform_int_distribution<int> exponent(-12, 2);
    std::uniform_int_distribution<int> half(0, 0x4BFF);  // subnormals up to just under 16
    const auto value = [&]() -> T {
        if constexpr (std::is_same_v<T, float>) {
            return std::ldexp(mantissa(rng), exponent(rng));
        } else {
            return static_cast<T>(half(rng) | (half(rng) % 2) << 15);
        }
    };
    for (std::size_t dim = 1; dim <= 40; ++dim) {
        for (const std::size_t positions :
             {std::size_t{1}, std::size_t{31}, std::size_t{32}, std::size_t{75}}) {
            const std::size_t stride = dim + 3;
            std::vector<float> q(dim);
            std::vector<T> keys(positions * stride);
            std::vector<T> values(positions * stride);
            for (auto& v : q) {
                v = std::ldexp(mantissa(rng), exponent(rng));
            }
            for (auto& v : keys) {
                v = value();
            }
            for (auto& v : values) {
                v = value();
            }
            std::vector<k::KvChunk<T>> chunks;
            for (std::size_t at = 0; at < positions; at += k::kAttentionChunk) {
                chunks.push_back({keys.data() + at * stride, values.data() + at * stride,
                                  std::min(k::kAttentionChunk, positions - at)});
            }
            std::vector<float> want(dim);
            ASSERT_TRUE(k::set_isa(k::Isa::scalar));
            k::attention<T>(q, chunks, stride, 0.5F, want);
            for (const k::Isa isa : isas) {
                ASSERT_TRUE(k::set_isa(isa));
                std::vector<float> got(dim);
                k::attention<T>(q, chunks, stride, 0.5F, got);
                for (std::size_t i = 0; i < dim; ++i) {
                    ASSERT_EQ(std::bit_cast<std::uint32_t>(got[i]), std::bit_cast<std::uint32_t>(want[i]))
                        << k::isa_name(isa) << ", dim " << dim << ", " << positions << " positions, " << i;
                }
            }
        }
    }
}

TEST_F(Simd, AttentionF32MatchesScalarReference) { expect_attention_matches<float>(isas()); }
TEST_F(Simd, AttentionF16MatchesScalarReference) { expect_attention_matches<std::uint16_t>(isas()); }

TEST_F(Simd, TheBestInstructionSetIsTheDefaultAndNamesRoundTrip) {
    EXPECT_EQ(k::active_isa(), k::best_isa());
    for (const k::Isa isa : {k::Isa::scalar, k::Isa::avx2, k::Isa::neon, k::Isa::neon_dot}) {
        EXPECT_EQ(k::isa_from_name(k::isa_name(isa)), isa);
    }
    EXPECT_FALSE(k::isa_from_name("sse9").has_value());
    EXPECT_TRUE(k::set_isa(k::Isa::scalar));
    EXPECT_EQ(k::active_isa(), k::Isa::scalar);
}

}  // namespace
