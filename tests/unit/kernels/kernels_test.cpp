#include "tunvord/kernels/kernels.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "tunvord/gguf/gguf.hpp"
#include "tunvord/kernels/blocks.hpp"

namespace {

namespace k = tunvord::kernels;
using k::WeightType;

constexpr std::string_view kFixtures = TUNVORD_FIXTURES;

struct TypeCase {
    WeightType type;
    const char* name;
};

constexpr std::array<TypeCase, 8> kTypes = {{{WeightType::f32, "F32"},
                                             {WeightType::f16, "F16"},
                                             {WeightType::bf16, "BF16"},
                                             {WeightType::q8_0, "Q8_0"},
                                             {WeightType::q4_0, "Q4_0"},
                                             {WeightType::q4_k, "Q4_K"},
                                             {WeightType::q5_k, "Q5_K"},
                                             {WeightType::q6_k, "Q6_K"}}};

const tunvord::gguf::File& blocks() {
    static const auto file = tunvord::gguf::File::open(std::string(kFixtures) + "/kernel-blocks.gguf");
    if (!file) {
        throw std::runtime_error(file.error().message);
    }
    return *file;
}

std::vector<float> floats(const tunvord::gguf::Tensor& t) {
    std::vector<float> out(t.data.size() / sizeof(float));
    std::memcpy(out.data(), t.data.data(), t.data.size());
    return out;
}

std::uint32_t bits(float f) { return std::bit_cast<std::uint32_t>(f); }

TEST(Kernels, HalfConversionsRoundTripEveryHalf) {
    for (std::uint32_t h = 0; h < 0x10000U; ++h) {
        const auto half = static_cast<std::uint16_t>(h);
        const float f = k::f16_to_f32(half);
        if (std::isnan(f)) {
            EXPECT_TRUE(std::isnan(k::f16_to_f32(k::f32_to_f16(f))));
        } else {
            EXPECT_EQ(k::f32_to_f16(f), half) << h;
        }
    }
}

TEST(Kernels, FloatToHalfRoundsHalfToEven) {
    EXPECT_EQ(k::f32_to_f16(1.0F), 0x3C00);
    EXPECT_EQ(k::f32_to_f16(1.0F + 0x1p-11F), 0x3C00);      // tie, even stays
    EXPECT_EQ(k::f32_to_f16(1.0F + 3 * 0x1p-11F), 0x3C02);  // tie, odd rounds up
    EXPECT_EQ(k::f32_to_f16(65504.0F), 0x7BFF);
    EXPECT_EQ(k::f32_to_f16(65519.0F), 0x7BFF);
    EXPECT_EQ(k::f32_to_f16(65520.0F), 0x7C00);  // rounds past the largest half
    EXPECT_EQ(k::f32_to_f16(0x1p-24F), 0x0001);
    EXPECT_EQ(k::f32_to_f16(0x1p-25F), 0x0000);      // tie between 0 and the smallest subnormal
    EXPECT_EQ(k::f32_to_f16(3 * 0x1p-25F), 0x0002);  // tie, odd rounds up
    EXPECT_EQ(k::f32_to_f16(-2.0F), 0xC000);
    EXPECT_EQ(k::f32_to_f16(0x1p-14F - 0x1p-25F), 0x0400);  // rounds up into the normals
}

// Every type decodes to exactly what gguf-py's numpy code decodes the same bytes to.
TEST(Kernels, DequantizeMatchesGgufPyBitForBit) {
    for (const auto& c : kTypes) {
        const auto* raw = blocks().tensor(std::string(c.name) + ".raw");
        const auto* want = blocks().tensor(std::string(c.name) + ".f32");
        ASSERT_NE(raw, nullptr);
        ASSERT_NE(want, nullptr);
        const auto expected = floats(*want);
        const std::size_t cols = raw->row_length();
        std::vector<float> row(cols);
        for (std::size_t r = 0; r < raw->rows(); ++r) {
            k::dequantize_row(c.type, raw->data.data() + r * raw->row_bytes(), row);
            for (std::size_t i = 0; i < cols; ++i) {
                ASSERT_EQ(bits(row[i]), bits(expected[r * cols + i]))
                    << c.name << " row " << r << " value " << i;
            }
        }
    }
}

// A double-precision dot product of the decoded weights with the decoded activations: the
// kernels' integer and float arithmetic must agree with it to float rounding.
TEST(Kernels, DotProductsAgreeWithDoublePrecision) {
    const auto x = floats(*blocks().tensor("x"));
    for (const auto& c : kTypes) {
        const auto* raw = blocks().tensor(std::string(c.name) + ".raw");
        const std::size_t cols = raw->row_length();
        const auto format = k::activation_format(c.type);
        std::vector<std::byte> xq(k::quantized_bytes(format, cols));
        k::quantize_activations(format, x, xq);
        // The activations as the kernel sees them: decoded from their quantised blocks.
        std::vector<float> xs(x);
        if (format == k::ActivationFormat::q8_0) {
            k::dequantize_row(WeightType::q8_0, xq.data(), xs);
        } else if (format == k::ActivationFormat::q8_k) {
            for (std::size_t b = 0; b < cols / k::kQK_K; ++b) {
                k::BlockQ8_K block{};
                std::memcpy(&block, xq.data() + b * sizeof block, sizeof block);
                for (std::size_t i = 0; i < k::kQK_K; ++i) {
                    xs[b * k::kQK_K + i] = static_cast<float>(static_cast<double>(block.qs[i]) * block.d);
                }
            }
        }
        std::vector<float> w(cols);
        for (std::size_t r = 0; r < raw->rows(); ++r) {
            const std::byte* row = raw->data.data() + r * raw->row_bytes();
            k::dequantize_row(c.type, row, w);
            double exact = 0;
            double magnitude = 0;
            for (std::size_t i = 0; i < cols; ++i) {
                exact += static_cast<double>(w[i]) * xs[i];
                magnitude += std::fabs(static_cast<double>(w[i]) * xs[i]);
            }
            const float got = k::dot_row(c.type, row, x.data(), xq.data(), cols);
            EXPECT_NEAR(got, exact, 2e-6 * magnitude) << c.name << " row " << r;
        }
    }
}

// The float dot product follows the stated rule exactly: element i into partial i % 8 by FMA,
// then the fixed tree. Values of very different sizes make any other order give other bits.
TEST(Kernels, FloatDotUsesEightPartialsAndTheFixedTree) {
    std::mt19937 rng(7);  // NOLINT(bugprone-random-generator-seed,cert-msc51-cpp): a fixed seed keeps the
                          // test reproducible
    std::uniform_real_distribution<float> mantissa(1.0F, 2.0F);
    std::uniform_int_distribution<int> exponent(-20, 20);
    std::vector<float> w(203);
    std::vector<float> x(203);
    for (std::size_t i = 0; i < w.size(); ++i) {
        w[i] = std::ldexp(mantissa(rng), exponent(rng)) * (i % 3 == 0 ? -1.0F : 1.0F);
        x[i] = std::ldexp(mantissa(rng), exponent(rng));
    }
    std::array<float, 8> p{};
    for (std::size_t i = 0; i < w.size(); ++i) {
        p[i % 8] = std::fma(w[i], x[i], p[i % 8]);
    }
    const float want = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
    const float got = k::dot_row(WeightType::f32, reinterpret_cast<const std::byte*>(w.data()), x.data(),
                                 nullptr, w.size());
    EXPECT_EQ(bits(got), bits(want));
}

TEST(Kernels, ActivationQuantisationRoundsHalfToEven) {
    // amax 127 makes the scale exactly 1, so each value is rounded as written.
    std::vector<float> x(32, 0.0F);
    x[0] = 127.0F;
    x[1] = 0.5F;
    x[2] = 1.5F;
    x[3] = 2.5F;
    x[4] = -2.5F;
    x[5] = -126.5F;
    std::vector<std::byte> q(k::quantized_bytes(k::ActivationFormat::q8_0, 32));
    k::quantize_activations(k::ActivationFormat::q8_0, x, q);
    k::BlockQ8_0 block{};
    std::memcpy(&block, q.data(), sizeof block);
    EXPECT_EQ(k::f16_to_f32(block.d), 1.0F);
    EXPECT_EQ(block.qs[0], 127);
    EXPECT_EQ(block.qs[1], 0);
    EXPECT_EQ(block.qs[2], 2);
    EXPECT_EQ(block.qs[3], 2);
    EXPECT_EQ(block.qs[4], -2);
    EXPECT_EQ(block.qs[5], -126);
}

TEST(Kernels, ExpIsWithinTwoUlpOverTheNormalRange) {
    int worst = 0;
    for (int step = 0; step < 12940; ++step) {
        const float x = -87.0F + 0.0137F * static_cast<float>(step);
        const float got = k::exp_f32(x);
        const auto want = static_cast<float>(std::exp(static_cast<double>(x)));
        const int ulps = std::abs(static_cast<int>(bits(got)) - static_cast<int>(bits(want)));
        worst = std::max(worst, ulps);
    }
    EXPECT_LE(worst, 2);
    EXPECT_EQ(k::exp_f32(0.0F), 1.0F);
    EXPECT_EQ(k::exp_f32(-std::numeric_limits<float>::infinity()), 0.0F);
    EXPECT_EQ(k::exp_f32(89.0F), std::numeric_limits<float>::infinity());
    EXPECT_TRUE(std::isnan(k::exp_f32(std::numeric_limits<float>::quiet_NaN())));
    EXPECT_GT(k::exp_f32(-100.0F), 0.0F);  // subnormal results still come out
    EXPECT_NEAR(k::exp_f32(-100.0F), std::exp(-100.0), 1e-45);
}

TEST(Kernels, SiluMatchesItsDefinition) {
    for (float x : {-20.0F, -1.0F, 0.0F, 0.5F, 3.0F, 50.0F}) {
        EXPECT_NEAR(k::silu(x), x / (1.0 + std::exp(-static_cast<double>(x))), 1e-6 * (1 + std::fabs(x)));
    }
}

TEST(Kernels, RmsNormMatchesDoublePrecision) {
    std::vector<float> x = {1.0F, -2.0F, 3.0F, 0.5F, 7.0F, -1.25F, 0.0F, 4.0F, 2.0F, -3.0F};
    std::vector<float> w = {1.0F, 0.5F, 2.0F, 1.0F, 1.0F, 1.5F, 1.0F, 0.25F, 1.0F, -1.0F};
    std::vector<float> out(x.size());
    k::rms_norm(x, w, 1e-6F, out);
    double squares = 0;
    for (float v : x) {
        squares += static_cast<double>(v) * v;
    }
    const double scale = 1.0 / std::sqrt(squares / static_cast<double>(x.size()) + 1e-6);
    for (std::size_t i = 0; i < x.size(); ++i) {
        EXPECT_NEAR(out[i], x[i] * scale * w[i], 1e-6);
    }
}

TEST(Kernels, RopeRotatesPairsAndKeepsNorms) {
    const auto table = k::RopeTable::make(8, 16, 10000.0);
    std::vector<float> head = {1, 2, 3, 4, 5, 6, 7, 8};
    const auto original = head;
    k::rope_neox(head, table, 0);
    EXPECT_EQ(head, original);  // position 0 is the identity
    k::rope_neox(head, table, 5);
    for (std::size_t i = 0; i < 4; ++i) {
        const double angle = 5.0 * std::pow(10000.0, -2.0 * static_cast<double>(i) / 8.0);
        EXPECT_NEAR(head[i], original[i] * std::cos(angle) - original[i + 4] * std::sin(angle), 1e-5);
        EXPECT_NEAR(head[i + 4], original[i] * std::sin(angle) + original[i + 4] * std::cos(angle), 1e-5);
    }
}

// Attention over 70 positions in three chunks, against a plain double-precision softmax.
TEST(Kernels, AttentionMatchesASoftmaxOverEveryPosition) {
    constexpr std::size_t d = 16;
    constexpr std::size_t n = 70;
    std::mt19937 rng(3);  // NOLINT(bugprone-random-generator-seed,cert-msc51-cpp): a fixed seed keeps the
                          // test reproducible
    std::normal_distribution<float> normal;
    std::vector<float> q(d);
    std::vector<float> keys(n * d);
    std::vector<float> values(n * d);
    for (auto* v : {&q, &keys, &values}) {
        for (float& f : *v) {
            f = normal(rng) * 2.0F;
        }
    }
    std::vector<k::KvChunk<float>> chunks;
    for (std::size_t start = 0; start < n; start += k::kAttentionChunk) {
        chunks.push_back(
            {keys.data() + start * d, values.data() + start * d, std::min(k::kAttentionChunk, n - start)});
    }
    const float scale = 0.25F;
    std::vector<float> out(d);
    k::attention<float>(q, chunks, d, scale, out);

    std::vector<double> scores(n);
    double max = -1e300;
    for (std::size_t t = 0; t < n; ++t) {
        double s = 0;
        for (std::size_t i = 0; i < d; ++i) {
            s += static_cast<double>(q[i]) * keys[t * d + i];
        }
        scores[t] = s * scale;
        max = std::max(max, scores[t]);
    }
    double total = 0;
    for (double& s : scores) {
        s = std::exp(s - max);
        total += s;
    }
    for (std::size_t i = 0; i < d; ++i) {
        double want = 0;
        for (std::size_t t = 0; t < n; ++t) {
            want += scores[t] / total * values[t * d + i];
        }
        EXPECT_NEAR(out[i], want, 1e-5);
    }

    // Half-precision keys and values holding the same numbers give the same bits.
    std::vector<std::uint16_t> keys16(keys.size());
    std::vector<std::uint16_t> values16(values.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys16[i] = k::f32_to_f16(keys[i]);
        values16[i] = k::f32_to_f16(values[i]);
        keys[i] = k::f16_to_f32(keys16[i]);
        values[i] = k::f16_to_f32(values16[i]);
    }
    std::vector<k::KvChunk<std::uint16_t>> chunks16;
    for (std::size_t c = 0; c < chunks.size(); ++c) {
        const std::size_t start = c * k::kAttentionChunk;
        chunks16.push_back({keys16.data() + start * d, values16.data() + start * d, chunks[c].count});
    }
    std::vector<float> out32(d);
    std::vector<float> out16(d);
    k::attention<float>(q, chunks, d, scale, out32);
    k::attention<std::uint16_t>(q, chunks16, d, scale, out16);
    for (std::size_t i = 0; i < d; ++i) {
        EXPECT_EQ(bits(out16[i]), bits(out32[i]));
    }
}

}  // namespace
