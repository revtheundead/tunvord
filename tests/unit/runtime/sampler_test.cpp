#include "tunvord/runtime/sampler.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <map>
#include <span>
#include <vector>

namespace {

using tunvord::runtime::Sampler;
using tunvord::runtime::SamplingParams;

// Logits whose softmax at temperature 1 is roughly 0.64, 0.24, 0.09, 0.03 and a little.
constexpr std::array<float, 5> kLogits = {2.0F, 1.0F, 0.0F, -1.0F, -4.0F};
const std::vector<std::int32_t> kNone;

// Default parameters with one change.
template <typename Change>
SamplingParams with(Change change) {
    SamplingParams p;
    change(p);
    return p;
}

std::int32_t sample(const SamplingParams& p, std::uint64_t index, std::span<const float> logits = kLogits,
                    const std::vector<std::int32_t>& output = kNone) {
    Sampler s(logits.size());
    return s.sample(p, logits, kNone, output, index, 0).token;
}

std::map<std::int32_t, int> histogram(const SamplingParams& p, int draws) {
    std::map<std::int32_t, int> h;
    Sampler s(kLogits.size());
    for (int i = 0; i < draws; ++i) {
        ++h[s.sample(p, kLogits, kNone, kNone, static_cast<std::uint64_t>(i), 0).token];
    }
    return h;
}

TEST(Sampler, TemperatureZeroTakesTheMostLikelyTokenAndTiesGoToTheLowerId) {
    SamplingParams p;
    p.temperature = 0;
    EXPECT_EQ(sample(p, 0), 0);
    constexpr std::array<float, 3> kTie = {1.0F, 3.0F, 3.0F};
    EXPECT_EQ(sample(p, 0, kTie), 1);
}

TEST(Sampler, DrawsFollowTheSoftmax) {
    SamplingParams p;
    p.seed = 42;
    const int draws = 20000;
    const auto h = histogram(p, draws);
    double total = 0;
    for (float l : kLogits) {
        total += std::exp(static_cast<double>(l));
    }
    for (std::int32_t t = 0; t < 5; ++t) {
        const double expected = std::exp(static_cast<double>(kLogits[static_cast<std::size_t>(t)])) / total;
        const double seen = h.contains(t) ? h.at(t) / static_cast<double>(draws) : 0.0;
        // Four standard deviations of a binomial proportion.
        EXPECT_NEAR(seen, expected, 4 * std::sqrt(expected * (1 - expected) / draws) + 1e-4) << "token " << t;
    }
}

TEST(Sampler, TheSameSeedAndIndexGiveTheSameTokenWhateverCameBefore) {
    SamplingParams p;
    p.seed = 7;
    Sampler a(kLogits.size());
    Sampler b(kLogits.size());
    // b draws other indices first; a draw depends only on (seed, index).
    for (std::uint64_t i = 100; i < 150; ++i) {
        (void)b.sample(p, kLogits, kNone, kNone, i, 0);
    }
    for (std::uint64_t i = 0; i < 50; ++i) {
        EXPECT_EQ(a.sample(p, kLogits, kNone, kNone, i, 0).token,
                  b.sample(p, kLogits, kNone, kNone, i, 0).token);
    }
    p.seed = 8;
    int differ = 0;
    for (std::uint64_t i = 0; i < 50; ++i) {
        differ += sample(p, i) != sample(with([](SamplingParams& q) { q.seed = 7; }), i) ? 1 : 0;
    }
    EXPECT_GT(differ, 5);
}

TEST(Sampler, TopKTopPAndMinPCutTheTail) {
    SamplingParams p;
    p.top_k = 2;
    auto h = histogram(p, 2000);
    EXPECT_EQ(h.size(), 2U);
    p = {};
    p.top_p = 0.7F;  // 0.64 alone is short of 0.7, so the top two remain
    h = histogram(p, 2000);
    EXPECT_EQ(h.size(), 2U);
    p = {};
    p.min_p = 0.2F;  // keeps tokens at least 0.2 times as likely as the top one: e^-1 > 0.2 > e^-2
    h = histogram(p, 2000);
    EXPECT_EQ(h.size(), 2U);
    p = {};
    p.top_k = 1;
    EXPECT_EQ(histogram(p, 200).size(), 1U);
}

TEST(Sampler, TemperatureComesLastAndSharpens) {
    SamplingParams p;
    p.temperature = 0.1F;
    const auto h = histogram(p, 2000);
    EXPECT_GT(h.at(0), 1990);
}

TEST(Sampler, BiasAndPenaltiesMoveTheLogits) {
    SamplingParams p;
    p.temperature = 0;
    p.logit_bias = {{4, 10.0F}};
    EXPECT_EQ(sample(p, 0), 4);
    p = {};
    p.temperature = 0;
    p.presence_penalty = 1.5F;  // token 0 drops to 0.5, below token 1
    EXPECT_EQ(sample(p, 0, kLogits, {0}), 1);
    p.presence_penalty = 0;
    p.frequency_penalty = 0.6F;  // two uses: 2.0 - 1.2 = 0.8 < 1.0
    EXPECT_EQ(sample(p, 0, kLogits, {0, 0}), 1);
    p.frequency_penalty = 0;
    p.repetition_penalty = 2.5F;  // positive logits divide: 2.0 / 2.5 = 0.8 < 1.0
    EXPECT_EQ(sample(p, 0, kLogits, {0}), 1);
}

TEST(Sampler, LogprobsAreTheModelsOwnDistribution) {
    SamplingParams p;
    p.temperature = 0;
    p.logit_bias = {{4, 10.0F}};
    Sampler s(kLogits.size());
    const auto r = s.sample(p, kLogits, kNone, kNone, 0, 3);
    double total = 0;
    for (float l : kLogits) {
        total += std::exp(static_cast<double>(l));
    }
    EXPECT_EQ(r.token, 4);
    EXPECT_NEAR(r.logprob, -4.0 - std::log(total), 1e-6);  // the bias doesn't change the logprob
    ASSERT_EQ(r.top.size(), 3U);
    EXPECT_EQ(r.top[0].token, 0);
    EXPECT_EQ(r.top[2].token, 2);
    EXPECT_NEAR(r.top[0].logprob, 2.0 - std::log(total), 1e-6);
}

TEST(Sampler, ParametersAreChecked) {
    using tunvord::runtime::validate;
    EXPECT_TRUE(validate({}, 5));
    EXPECT_EQ(validate(with([](SamplingParams& q) { q.temperature = 2.5F; }), 5).error().message,
              "temperature must be between 0 and 2");
    EXPECT_FALSE(validate(with([](SamplingParams& q) { q.top_p = 0.0F; }), 5));
    EXPECT_FALSE(validate(with([](SamplingParams& q) { q.top_k = -1; }), 5));
    EXPECT_FALSE(validate(with([](SamplingParams& q) { q.presence_penalty = 3.0F; }), 5));
    EXPECT_EQ(validate(with([](SamplingParams& q) { q.logit_bias = {{5, 1.0F}}; }), 5).error().message,
              "logit_bias names token 5, which is outside the vocabulary");
}

TEST(Sampler, UniformNumbersAreInRangeAndSpread) {
    double sum = 0;
    for (std::uint64_t i = 0; i < 10000; ++i) {
        const double u = tunvord::runtime::uniform(3, i);
        ASSERT_GE(u, 0.0);
        ASSERT_LT(u, 1.0);
        sum += u;
    }
    EXPECT_NEAR(sum / 10000, 0.5, 0.02);
}

}  // namespace
