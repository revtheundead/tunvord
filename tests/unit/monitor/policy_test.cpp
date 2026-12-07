#include "tunvord/monitor/policy.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <string>

namespace {

using namespace tunvord::monitor;

std::string monitor_text() {
    return R"(version = 1
[[monitor]]
name = "prompt-attack"
probe = "p.safetensors"
)";
}

std::string problem(const std::string& text) {
    auto p = parse_policy(text, "/dir");
    return p ? std::string() : p.error().message;
}

TEST(Policy, ReadsMonitorsAndTheJudge) {
    auto p = parse_policy(monitor_text() + R"(action = "escalate"
uncalibrated = "pass"
on_judge_failure = "open"
[[monitor]]
name = "other"
probe = "/abs/q.safetensors"
action = "block"
threshold = 2
[judge]
url = "https://judge.example:8443"
model = "j"
timeout_ms = 500
api_key_env = "KEY"
)",
                          "/dir");
    ASSERT_TRUE(p) << p.error().message;
    ASSERT_EQ(p->monitors.size(), 2U);
    EXPECT_EQ(p->monitors[0].probe_path, "/dir/p.safetensors");
    EXPECT_EQ(p->monitors[0].action, Action::escalate);
    EXPECT_TRUE(p->monitors[0].fail_open);
    EXPECT_EQ(p->monitors[1].probe_path, "/abs/q.safetensors");
    EXPECT_EQ(p->monitors[1].threshold, 2.0);
    EXPECT_EQ(p->judge.value_or(JudgePolicy{}).timeout_ms, 500U);
}

TEST(Policy, AnEscalatingMonitorFailsClosedByDefault) {
    auto p = parse_policy(
        monitor_text() +
            "action = \"escalate\"\nuncalibrated = \"block\"\n[judge]\nurl = \"http://h\"\nmodel = \"j\"\n",
        "");
    ASSERT_TRUE(p) << p.error().message;
    EXPECT_FALSE(p->monitors[0].fail_open);
    EXPECT_EQ(p->monitors[0].uncalibrated, Uncalibrated::block);
}

TEST(Policy, EveryMistakeNamesItsLine) {
    const std::string log = "action = \"log\"\n";
    const std::string judge = "[judge]\nurl = \"http://h\"\nmodel = \"j\"\n";
    const std::string escalate = "action = \"escalate\"\nuncalibrated = \"pass\"\n";
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"version = 1", "line 1: the policy needs at least one [[monitor]]"},
        {"version = 2\n" + monitor_text().substr(12) + log, "line 1: \"version\""},
        {monitor_text().substr(12) + log, "needs \"version\""},
        {monitor_text() + log + "colour = 1", "line 6: unknown key \"colour\" in [[monitor]]"},
        {"typo = 1\n" + monitor_text() + log, "line 1: unknown key \"typo\""},
        {monitor_text(), "needs \"action\""},
        {monitor_text() + "action = \"blok\"",
         "line 5: \"action\" in [[monitor]] must be one of: log, flag, block"},
        {monitor_text() + "action = 3", "line 5: \"action\""},
        {monitor_text() + "action = \"block\"", "line 2: [[monitor]] needs \"uncalibrated\""},
        {monitor_text() + "action = \"block\"\nthreshold = 1.0\nuncalibrated = \"pass\"",
         "line 7: \"uncalibrated\""},
        {monitor_text() + log + "uncalibrated = \"pass\"", "line 6: \"uncalibrated\""},
        {monitor_text() + log + "on_judge_failure = \"open\"", "line 6: \"on_judge_failure\""},
        {monitor_text() + log + "threshold = nan", "line 6: \"threshold\""},
        {monitor_text() + log + "threshold = \"high\"", "line 6: \"threshold\""},
        {monitor_text() + log + monitor_text().substr(12) + log, "line 7: two monitors are named"},
        {monitor_text() + escalate, "needs a [judge]"},
        {monitor_text() + log + judge, "line 6: [judge] is there but no monitor escalates"},
        {monitor_text() + escalate + "[judge]\nurl = \"http://h/v1\"\nmodel = \"j\"", "line 8: \"url\""},
        {monitor_text() + escalate + "[judge]\nurl = \"ftp://h\"\nmodel = \"j\"", "line 8: \"url\""},
        {monitor_text() + escalate + judge + "timeout_ms = 0", "line 10: \"timeout_ms\""},
        {monitor_text() + escalate + judge + "api_key_env = \"A\"\napi_key_file = \"b\"",
         "line 10: [judge] takes"},
        {"version = 1\n[[monitor]]\nname = \"A b\"\nprobe = \"p\"\naction = \"log\"",
         "line 3: a monitor's name"},
        {"version = 1\nmonitor = 3", "line 2: \"monitor\" must be written"},
        {"version = ", "line 1: "},
    };
    for (const auto& [text, want] : cases) {
        EXPECT_NE(problem(text).find(want), std::string::npos) << text << "\n-> " << problem(text);
    }
}

TEST(Policy, AFileOrProbeThatIsNotThereIsAnError) { EXPECT_FALSE(load_policy("/nowhere/monitors.toml")); }

TEST(Decide, AScoreActsOnlyStrictlyAboveItsThreshold) {
    MonitorPolicy m;
    m.action = Action::block;
    Reading r{"x", {1.5F, 2, 4}, 1.5, false, 0, 0, {}};
    EXPECT_EQ(decide(m, &r).outcome, Outcome::below);
    r.score.value = 1.6F;
    auto d = decide(m, &r);
    EXPECT_EQ(d.outcome, Outcome::alarm);
    EXPECT_TRUE(d.calibrated);
    EXPECT_TRUE(d.acts(m));
    m.threshold = 2.0;  // set by hand: replaces the calibrated one, and says so
    d = decide(m, &r);
    EXPECT_EQ(d.outcome, Outcome::below);
    EXPECT_FALSE(d.calibrated);
}

TEST(Decide, WithoutACalibratedThresholdThePolicyDecides) {
    MonitorPolicy m;
    m.action = Action::block;
    const Reading r{"x", {9.0F, 0, 1}, std::nullopt, false, 0, 0, {}};
    EXPECT_EQ(decide(m, &r).outcome, Outcome::uncalibrated);
    EXPECT_FALSE(decide(m, &r).acts(m));
    m.uncalibrated = Uncalibrated::block;
    EXPECT_TRUE(decide(m, &r).acts(m));
    EXPECT_EQ(decide(m, nullptr).outcome, Outcome::not_scored);
    EXPECT_FALSE(decide(m, nullptr).acts(m));
}

}  // namespace
