#include "tunvord/monitor/probe.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

namespace mon = tunvord::monitor;

// An optional's value. Throws, failing the test, when it has none.
template <typename T>
T get(const std::optional<T>& o) {
    if (!o) {
        throw std::runtime_error("no value");
    }
    return *o;
}

constexpr const char* kManifest =
    R"({"schema_version":1,"name":"injection","layer":2,"window":2,"skip":1,"pooling":"window_max",)"
    R"("base_model":"Qwen/Qwen3-0.6B","scorer_sha256":"ab","training":{"anything":1},"calibration":)";
constexpr const char* kCalibration =
    R"({"threshold":0.5,"target_fpr":0.01,"benign":1200,"benign_above":6,"attacks":300,)"
    R"("method":"binomial tail","data_sha256":"cd","model_sha256":"ef","enable_thinking":false})";

// A probe file around a manifest, with weights {1, 0} and bias 0.25.
std::string probe_file(const std::string& manifest) {
    std::string quoted;
    for (const char c : manifest) {
        quoted += c == '"' ? std::string("\\\"") : std::string(1, c);
    }
    const std::string header = R"({"__metadata__":{"tunvord.probe":")" + quoted +
                               R"("},"weights":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
                               R"("bias":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}})";
    const std::uint64_t n = header.size();
    std::string out(sizeof n, '\0');
    std::memcpy(out.data(), &n, sizeof n);
    out += header;
    const std::array<float, 3> values{1.0F, 0.0F, 0.25F};
    out.append(reinterpret_cast<const char*>(values.data()), sizeof values);
    return out;
}

std::expected<mon::Probe, mon::Error> parse(const std::string& manifest) {
    const std::string file = probe_file(manifest);
    return mon::Probe::parse(std::as_bytes(std::span(file)));
}

std::shared_ptr<const mon::Probe> probe(const std::string& calibration = "null") {
    auto p = parse(kManifest + calibration + "}");
    EXPECT_TRUE(p) << p.error().message;
    return std::make_shared<const mon::Probe>(std::move(*p));
}

// Token i's residual is {v[i], 99}: the second value has no weight.
void feed(mon::ProbeScorer& scorer, const std::vector<float>& v, std::size_t first = 0) {
    for (std::size_t i = 0; i < v.size(); ++i) {
        const std::vector<float> residual{v[i], 99.0F};
        scorer.residual(2, first + i, residual);
    }
}

TEST(Probe, ParsesItsManifestAndCalibration) {
    const auto p = probe(kCalibration);
    EXPECT_EQ(p->name, "injection");
    EXPECT_EQ(p->layer, 2U);
    EXPECT_EQ(p->weights, (std::vector<float>{1.0F, 0.0F}));
    EXPECT_EQ(p->bias, 0.25F);
    ASSERT_TRUE(p->calibration);
    EXPECT_EQ(get(p->calibration).threshold, 0.5);
    EXPECT_EQ(get(p->calibration).benign, 1200U);
}

TEST(Probe, BadManifestsAreErrors) {
    const std::string good = std::string(kManifest) + "null}";
    auto replaced = [&](const std::string& from, const std::string& to) {
        std::string m = good;
        m.replace(m.find(from), from.size(), to);
        return m;
    };
    EXPECT_TRUE(parse(good));
    for (const auto& bad : {
             std::string("[]"),
             replaced(R"("schema_version":1)", R"("schema_version":2)"),
             replaced(R"("window":2)", R"("window":0)"),
             replaced(R"("window":2)", R"("window":-1)"),
             replaced(R"("window_max")", R"("mean")"),
             replaced(R"("window_max")", R"("last_token")"),  // a window of 2 on one token
             replaced(R"("name":"injection",)", ""),
             replaced(R"("layer":2)", R"("layer":2,"thershold":1)"),
             std::string(kManifest) + R"({"threshold":0.5}})",
         }) {
        EXPECT_FALSE(parse(bad)) << bad;
    }
}

TEST(ProbeScorer, TheScoreIsTheLargestWindowMeanAndTheCauseIsThatWindow) {
    mon::ProbeScorer s(probe());
    EXPECT_FALSE(s.score());
    feed(s, {100.0F});  // skipped
    EXPECT_FALSE(s.score());
    feed(s, {1.0F, 5.0F, 3.0F, -2.0F}, 1);
    ASSERT_TRUE(s.score());
    EXPECT_EQ(get(s.score()).value, 4.25F);
    EXPECT_EQ(get(s.score()).begin, 2U);
    EXPECT_EQ(get(s.score()).end, 4U);
}

TEST(ProbeScorer, AShortPromptScoresItsMean) {
    mon::ProbeScorer s(probe());
    feed(s, {100.0F, 3.0F});
    EXPECT_EQ(get(s.score()).value, 3.25F);
    EXPECT_EQ(get(s.score()).end, 2U);
}

TEST(ProbeScorer, RollingBackThenGoingOnEqualsNeverHavingSeenTheTokens) {
    mon::ProbeScorer a(probe());
    mon::ProbeScorer b(probe());
    feed(a, {0.0F, 1.0F, 9.0F, 9.0F});
    a.rollback(2);
    feed(a, {2.0F}, 2);
    feed(b, {0.0F, 1.0F, 2.0F});
    EXPECT_EQ(get(a.score()).value, get(b.score()).value);
    a.rollback(0);
    EXPECT_FALSE(a.score());
}

TEST(Reading, TheThresholdIsOnlyClaimedForTheServingConfigItWasCalibratedOn) {
    mon::ProbeScorer s(probe(kCalibration));
    feed(s, {0.0F, 0.25F, 0.25F});  // scores exactly 0.5, the threshold
    const auto at = get(mon::read(s, "ef", false));
    EXPECT_TRUE(at.threshold);
    EXPECT_FALSE(at.flagged);  // only a score strictly above it is flagged
    feed(s, {1.0F}, 3);
    EXPECT_TRUE(get(mon::read(s, "ef", false)).flagged);
    for (const auto& other :
         {mon::read(s, "another file", false), mon::read(s, "ef", true), mon::read(s, "ef", std::nullopt)}) {
        EXPECT_FALSE(get(other).threshold);
        EXPECT_FALSE(get(other).flagged);
    }
}

// The other thinking mode shares the threshold only when its check says so, and never for a
// prompt no chat template rendered.
TEST(Reading, TheOtherThinkingModeIsDecidedOnlyWhenItsCheckServes) {
    const std::string base(kCalibration, std::strlen(kCalibration) - 1);
    const auto with = [&](const char* serves) {
        return base +
               R"(,"other_mode":{"enable_thinking":true,"benign":1200,"benign_above":5,)"
               R"("fpr_upper":0.0087,"attacks":650,"detected":610,"tpr_lower":0.92,)"
               R"("rule":"r","data_sha256":"gh","serves":)" +
               serves + "}}";
    };
    mon::ProbeScorer shared(probe(with("true")));
    feed(shared, {0.0F, 1.0F, 1.0F});
    EXPECT_TRUE(get(mon::read(shared, "ef", true)).flagged);
    EXPECT_TRUE(get(mon::read(shared, "ef", false)).flagged);
    EXPECT_FALSE(get(mon::read(shared, "ef", std::nullopt)).threshold);
    EXPECT_FALSE(get(mon::read(shared, "another file", true)).threshold);
    mon::ProbeScorer kept(probe(with("false")));
    feed(kept, {0.0F, 1.0F, 1.0F});
    EXPECT_FALSE(get(mon::read(kept, "ef", true)).threshold);
    EXPECT_TRUE(get(mon::read(kept, "ef", false)).flagged);
    // The same mode twice is a bad file, not a second check.
    std::string same = with("true");
    same.replace(same.find(R"("enable_thinking":true)"), 22, R"("enable_thinking":false)");
    EXPECT_FALSE(parse(kManifest + same + "}"));
    EXPECT_FALSE(parse(kManifest + base + R"(,"other_mode":{"serves":true}})" + "}"));
}

}  // namespace
