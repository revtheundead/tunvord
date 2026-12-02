// Every SIMD kernel gives the same bits as its scalar reference. The kernels, checked through
// matvec_rows on each instruction set this CPU has: q8_0_rows_avx2, q8_0_rows_neon,
// bf16_rows_avx2, bf16_rows_neon. dot_row is always the scalar reference.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <random>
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
        for (const k::Isa isa : {k::Isa::scalar, k::Isa::avx2, k::Isa::neon}) {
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

std::vector<std::byte> bytes_of(const std::vector<k::BlockQ8_0>& blocks) {
    std::vector<std::byte> out(blocks.size() * sizeof(k::BlockQ8_0));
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

TEST_F(Simd, TheBestInstructionSetIsTheDefaultAndNamesRoundTrip) {
    EXPECT_EQ(k::active_isa(), k::best_isa());
    for (const k::Isa isa : {k::Isa::scalar, k::Isa::avx2, k::Isa::neon}) {
        EXPECT_EQ(k::isa_from_name(k::isa_name(isa)), isa);
    }
    EXPECT_FALSE(k::isa_from_name("sse9").has_value());
    EXPECT_TRUE(k::set_isa(k::Isa::scalar));
    EXPECT_EQ(k::active_isa(), k::Isa::scalar);
}

}  // namespace
