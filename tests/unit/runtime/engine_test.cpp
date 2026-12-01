#include "tunvord/runtime/engine.hpp"

#include <gtest/gtest.h>

#include <chrono>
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

}  // namespace
