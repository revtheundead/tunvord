#include "tunvord/runtime/engine.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using tunvord::runtime::Delta;
using tunvord::runtime::Engine;
using tunvord::runtime::EngineOptions;
using tunvord::runtime::Finish;
using tunvord::runtime::FinishReason;
using tunvord::runtime::Job;
using tunvord::runtime::Rejection;
using tunvord::runtime::Request;

// An optional's value. Throws, failing the test, when it has none.
template <typename T>
T get(const std::optional<T>& o) {
    if (!o) {
        throw std::runtime_error("no value");
    }
    return *o;
}

std::string model_path() { return std::string(TUNVORD_FIXTURES) + "/tiny-qwen3-q8_0.gguf"; }

std::unique_ptr<Engine> open(EngineOptions o = {}) {
    if (o.context == EngineOptions{}.context) {
        o.context = 128;  // the tiny model's longest
    }
    auto e = Engine::open(model_path(), o);
    EXPECT_TRUE(e) << e.error().message;
    return std::move(*e);
}

struct Result {
    std::string content;
    std::vector<std::int32_t> tokens;
    Finish finish;
    std::vector<tunvord::monitor::Reading> read;
    std::vector<tunvord::runtime::Prefilled> prefilled;
};

Result collect(Job& job) {
    Result r;
    for (;;) {
        auto event = job.next(10s);
        if (!event) {
            ADD_FAILURE() << "no event in 10 s";
            return r;
        }
        if (auto* d = std::get_if<Delta>(&*event)) {
            r.content += d->content;
            for (const auto& t : d->tokens) {
                r.tokens.push_back(t.token);
            }
        } else if (auto* f = std::get_if<tunvord::runtime::Prefilled>(&*event)) {
            EXPECT_TRUE(r.tokens.empty()) << "prefill progress comes before the reply";
            r.prefilled.push_back(*f);
        } else if (auto* p = std::get_if<tunvord::runtime::PromptRead>(&*event)) {
            EXPECT_TRUE(r.tokens.empty()) << "the monitors' results come before the reply";
            r.read = std::move(p->readings);
        } else {
            r.finish = std::get<Finish>(*event);
            return r;
        }
    }
}

Request request(const Engine& e, std::size_t max_tokens, float temperature = 0, std::uint64_t seed = 0) {
    Request r;
    r.prompt = *e.tokenizer().encode("the quick brown fox", tunvord::tokenizer::Specials::as_text);
    r.max_tokens = max_tokens;
    r.sampling.temperature = temperature;
    r.sampling.seed = seed;
    return r;
}

void wait_for_free_cache(const Engine& e) {
    for (int i = 0; i < 500 && e.stats().kv_blocks_used != 0; ++i) {
        std::this_thread::sleep_for(10ms);
    }
    EXPECT_EQ(e.stats().kv_blocks_used, 0U);
}

TEST(Engine, GreedyRepliesAreRepeatableAndStopAtMaxTokens) {
    auto e = open();
    auto a = collect(**e->submit(request(*e, 12)));
    auto b = collect(**e->submit(request(*e, 12)));
    EXPECT_EQ(a.finish.reason, FinishReason::length);
    EXPECT_EQ(a.finish.usage.completion_tokens, 12U);
    EXPECT_EQ(a.finish.usage.prompt_tokens, request(*e, 1).prompt.size());
    EXPECT_EQ(a.tokens.size(), 12U);
    EXPECT_EQ(a.tokens, b.tokens);
    EXPECT_EQ(a.content, b.content);
    EXPECT_EQ(a.content, e->tokenizer().decode(a.tokens));
}

// Prefill progress, when asked for: one event per prefill step, counting up to the prompt's
// length, all before the reply; and none when not asked for.
TEST(Engine, PrefillProgressCountsEachStepBeforeTheReply) {
    EngineOptions o;
    o.prefill_chunk = 2;
    auto e = open(o);
    auto r = request(*e, 3);
    const std::size_t n = r.prompt.size();
    ASSERT_GT(n, 2U);
    r.report_prefill = true;
    auto with = collect(**e->submit(r));
    ASSERT_EQ(with.prefilled.size(), (n + 1) / 2);
    for (std::size_t i = 0; i < with.prefilled.size(); ++i) {
        EXPECT_EQ(with.prefilled[i].done, std::min(n, 2 * (i + 1)));
        EXPECT_EQ(with.prefilled[i].of, n);
    }
    auto without = collect(**e->submit(request(*e, 3)));
    EXPECT_TRUE(without.prefilled.empty());
    EXPECT_EQ(with.tokens, without.tokens);
}

// A request's tokens depend only on its own seed and position, not on what runs beside it.
TEST(Engine, ASeededReplyIsTheSameAloneOrBesideOthers) {
    EngineOptions o;
    o.max_streams = 3;
    auto e = open(o);
    const auto alone = collect(**e->submit(request(*e, 30, 1.0F, 5)));
    auto job = *e->submit(request(*e, 30, 1.0F, 5));
    auto other1 = *e->submit(request(*e, 40, 1.0F, 6));
    auto other2 = *e->submit(request(*e, 20, 0.7F, 7));
    const auto together = collect(*job);
    (void)collect(*other1);
    (void)collect(*other2);
    EXPECT_EQ(alone.tokens, together.tokens);
}

TEST(Engine, CancellingStopsWithinAStepAndFreesTheCache) {
    auto e = open();
    auto job = *e->submit(request(*e, 100));
    ASSERT_TRUE(job->next(10s).has_value());  // generation has started
    job->cancel();
    const auto r = collect(*job);
    EXPECT_EQ(r.finish.reason, FinishReason::cancelled);
    EXPECT_LT(r.finish.usage.completion_tokens, 100U);
    wait_for_free_cache(*e);
}

TEST(Engine, AFullQueueRejectsAsBusy) {
    EngineOptions o;
    o.max_streams = 1;
    o.max_queue = 1;
    auto e = open(o);
    auto running = *e->submit(request(*e, 100));
    ASSERT_TRUE(running->next(10s).has_value());  // started, so the queue is empty again
    auto waiting = *e->submit(request(*e, 100));
    auto rejected = e->submit(request(*e, 100));
    ASSERT_FALSE(rejected);
    EXPECT_EQ(rejected.error().kind, Rejection::Kind::busy);
    running->cancel();
    waiting->cancel();
    EXPECT_EQ(collect(*waiting).finish.reason, FinishReason::cancelled);
    wait_for_free_cache(*e);
}

TEST(Engine, LimitsAreCheckedWithTheirNumbers) {
    auto e = open();
    Request r = request(*e, 1);
    r.prompt.assign(128, 1);
    auto too_long = e->submit(r);
    ASSERT_FALSE(too_long);
    EXPECT_EQ(too_long.error().kind, Rejection::Kind::invalid);
    EXPECT_NE(too_long.error().message.find("128"), std::string::npos);
    r.prompt.assign(100, 1);
    r.max_tokens = 29;
    auto over = e->submit(r);
    ASSERT_FALSE(over);
    EXPECT_NE(over.error().message.find("max_tokens is 29"), std::string::npos);
    r.max_tokens = 0;  // as many as fit
    EXPECT_EQ((*e->submit(r))->max_tokens(), 28U);
    r.prompt = {1, 999};
    EXPECT_FALSE(e->submit(r));
}

TEST(Engine, AStopStringEndsTheReplyBeforeIt) {
    auto e = open();
    const auto full = collect(**e->submit(request(*e, 40)));
    ASSERT_GE(full.content.size(), 12U);
    // A stop string taken from the middle of the greedy reply: the reply must end right before it.
    const std::string stop = full.content.substr(full.content.size() / 2, 3);
    Request r = request(*e, 40);
    r.stop = {stop};
    const auto cut = collect(**e->submit(r));
    EXPECT_EQ(cut.finish.reason, FinishReason::stop);
    EXPECT_EQ(cut.content, full.content.substr(0, full.content.find(stop)));
}

TEST(Engine, TimeoutAndCloseEndRequests) {
    EngineOptions o;
    o.request_timeout = 0s;
    auto timed = open(o);
    EXPECT_EQ(collect(**timed->submit(request(*timed, 10))).finish.reason, FinishReason::timeout);

    auto e = open();
    auto job = *e->submit(request(*e, 100));
    ASSERT_TRUE(job->next(10s).has_value());
    e->stop_accepting();
    EXPECT_EQ(e->submit(request(*e, 5)).error().kind, Rejection::Kind::closed);
    e->close();
    EXPECT_EQ(collect(*job).finish.reason, FinishReason::shutdown);
}

// ---- Monitors and capture ----

std::shared_ptr<const tunvord::monitor::Probe> tiny_probe(const Engine& e, std::size_t layer) {
    auto p = std::make_shared<tunvord::monitor::Probe>();
    p->name = "tiny";
    p->layer = layer;
    p->window = 3;
    p->skip = 1;
    for (std::size_t i = 0; i < e.config().hidden; ++i) {
        p->weights.push_back(static_cast<float>(i % 7) - 3.0F);
    }
    p->bias = 0.5F;
    p->calibration = tunvord::monitor::Calibration{};
    p->calibration->threshold = -1e6;
    p->calibration->model_sha256 = "sha";
    return p;
}

TEST(EngineMonitors, APromptGetsTheSameScoreForAnyChunkingThreadsAndCompany) {
    const auto p = tiny_probe(*open(), 1);
    std::vector<float> scores;
    for (const std::size_t chunk : {std::size_t{1}, std::size_t{4}, std::size_t{32}}) {
        EngineOptions o;
        o.prefill_chunk = chunk;
        o.threads = chunk;
        o.spin = false;
        o.max_streams = 2;
        o.probes = {p};
        o.model_sha256 = "sha";
        auto e = open(o);
        auto r = request(*e, 4);
        r.enable_thinking = false;
        auto other = *e->submit(request(*e, 20));
        auto job = *e->submit(r);
        const auto result = collect(*job);
        const auto beside = collect(*other);
        ASSERT_EQ(result.finish.readings.size(), 1U);
        ASSERT_EQ(result.read.size(), 1U);
        EXPECT_EQ(result.read[0].score.value, result.finish.readings[0].score.value);
        EXPECT_TRUE(result.finish.readings[0].threshold);
        EXPECT_TRUE(result.finish.readings[0].flagged);
        // A plain prompt isn't what the threshold was calibrated on.
        ASSERT_EQ(beside.finish.readings.size(), 1U);
        EXPECT_FALSE(beside.finish.readings[0].threshold);
        scores.push_back(result.finish.readings[0].score.value);
        scores.push_back(beside.finish.readings[0].score.value);
    }
    for (const float s : scores) {
        EXPECT_EQ(s, scores[0]);
    }
}

TEST(EngineMonitors, APromptOnlyRequestGeneratesNothingAndCaptureSeesWhatTheProbeRead) {
    const auto p = tiny_probe(*open(), 0);
    EngineOptions o;
    o.probes = {p};
    auto e = open(o);
    auto r = request(*e, 5);
    r.prompt_only = true;
    const std::size_t hidden = e->config().hidden;
    auto seen = std::make_shared<tunvord::observe::ResidualCapture>(std::vector<std::size_t>{0}, hidden);
    r.consumer = seen;
    const std::size_t n = r.prompt.size();
    const auto result = collect(**e->submit(r));
    EXPECT_EQ(result.finish.reason, FinishReason::stop);
    EXPECT_TRUE(result.tokens.empty());
    ASSERT_EQ(seen->values(0).size(), n * hidden);
    tunvord::monitor::ProbeScorer again(p);
    for (std::size_t i = 0; i < n; ++i) {
        again.residual(0, i, seen->values(0).subspan(i * hidden, hidden));
    }
    ASSERT_EQ(result.finish.readings.size(), 1U);
    EXPECT_EQ(get(again.score()).value, result.finish.readings[0].score.value);
    wait_for_free_cache(*e);
}

TEST(EngineMonitors, ALayerLimitScoresTheSameAndIsCheckedAtSubmit) {
    const auto p = tiny_probe(*open(), 0);
    EngineOptions o;
    o.probes = {p};
    auto e = open(o);
    auto full = request(*e, 5);
    full.prompt_only = true;
    auto limited = full;
    limited.layers = 1;
    const auto a = collect(**e->submit(full));
    const auto b = collect(**e->submit(limited));
    ASSERT_EQ(a.finish.readings.size(), 1U);
    ASSERT_EQ(b.finish.readings.size(), 1U);
    EXPECT_EQ(a.finish.readings[0].score.value, b.finish.readings[0].score.value);
    EXPECT_EQ(b.finish.reason, FinishReason::stop);

    auto generating = request(*e, 5);
    generating.layers = 1;
    EXPECT_FALSE(e->submit(generating));
    auto too_many = limited;
    too_many.layers = e->config().layers + 1;
    EXPECT_FALSE(e->submit(too_many));
    auto no_limit = limited;
    no_limit.layers = 0;
    EXPECT_TRUE(e->submit(no_limit));
    wait_for_free_cache(*e);

    const auto deeper = std::make_shared<tunvord::monitor::Probe>(*tiny_probe(*open(), 1));
    EngineOptions o1;
    o1.probes = {deeper};
    auto e1 = open(o1);
    auto short_run = request(*e1, 5);
    short_run.prompt_only = true;
    short_run.layers = 1;
    EXPECT_FALSE(e1->submit(short_run));
}

TEST(EngineMonitors, AProbeForAnotherModelShapeIsRefused) {
    auto p = std::make_shared<tunvord::monitor::Probe>(*tiny_probe(*open(), 0));
    p->weights.push_back(1);
    EngineOptions o;
    o.context = 128;
    o.probes = {p};
    EXPECT_FALSE(Engine::open(model_path(), o));
    p->weights.pop_back();
    p->layer = 99;
    EXPECT_FALSE(Engine::open(model_path(), o));
}

}  // namespace
