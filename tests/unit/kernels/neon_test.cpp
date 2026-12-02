// Every NEON kernel gives the same bits as its scalar reference.
#include <gtest/gtest.h>

#include <bit>
#include <cstring>
#include <random>
#include <vector>

#include "tunvord/kernels/blocks.hpp"
#include "tunvord/kernels/kernels.hpp"

namespace {

namespace k = tunvord::kernels;

std::vector<std::byte> bytes_of(const std::vector<k::BlockQ8_0>& blocks) {
    std::vector<std::byte> out(blocks.size() * sizeof(k::BlockQ8_0));
    std::memcpy(out.data(), blocks.data(), out.size());
    return out;
}

// matvec_rows uses dot_q8_0_neon on Arm; dot_row is always the scalar code. Where there is no
// NEON the two are the same code and this still passes.
TEST(Neon, DotQ8_0MatchesScalarReference) {
    std::mt19937 rng(11);  // NOLINT(bugprone-random-generator-seed,cert-msc51-cpp): a fixed seed keeps the
                           // test reproducible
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
            const k::Matrix m{k::WeightType::q8_0, wb.data(), 3, blocks * k::kQK};
            std::vector<float> got(3, 0.0F);
            k::matvec_rows(m, nullptr, ab.data(), got.data(), 0, 3);
            for (std::size_t r = 0; r < 3; ++r) {
                const auto* row = wb.data() + r * blocks * sizeof(k::BlockQ8_0);
                const float want = k::dot_row(k::WeightType::q8_0, row, nullptr, ab.data(), m.cols);
                ASSERT_EQ(std::bit_cast<std::uint32_t>(got[r]), std::bit_cast<std::uint32_t>(want))
                    << blocks << " blocks, round " << round << ", row " << r;
            }
        }
    }
}

}  // namespace
