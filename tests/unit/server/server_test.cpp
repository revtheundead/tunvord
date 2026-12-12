// The server end to end: a real listener on a free port, the tiny model, and cpp-httplib's client.
#include "tunvord/server/server.hpp"

#include <httplib.h>

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "tunvord/intervene/control_vector.hpp"
#include "tunvord/server/judge.hpp"
#include "tunvord/server/sha256.hpp"

namespace {

using namespace std::chrono_literals;
using tunvord::server::Json;

std::string model_path() { return std::string(TUNVORD_FIXTURES) + "/tiny-qwen3-q8_0.gguf"; }

// An engine, a server on a free port, and every log line it writes.
class Running {
  public:
    explicit Running(tunvord::server::ServerOptions so = {}, tunvord::runtime::EngineOptions eo = {},
                     tunvord::server::Oversight oversight = {})
        : log_(tunvord::server::LogLevel::debug, tunvord::server::LogFormat::json,
               [this](std::string_view line) {
                   const std::scoped_lock lock(mutex_);
                   lines_.emplace_back(line);
               }) {
        eo.context = 128;
        auto e = tunvord::runtime::Engine::open(model_path(), eo);
        EXPECT_TRUE(e) << e.error().message;
        engine_ = std::move(*e);
        so.port = 0;
        so.heartbeat = 200ms;
        server_ = std::make_unique<tunvord::server::Server>(*engine_, so, log_, std::move(oversight));
        auto port = server_->bind();
        EXPECT_TRUE(port) << port.error().message;
        port_ = *port;
        thread_ = std::thread([this] { (void)server_->serve(); });
    }
    Running(const Running&) = delete;
    Running& operator=(const Running&) = delete;
    Running(Running&&) = delete;
    Running& operator=(Running&&) = delete;
    ~Running() {
        server_->shutdown();
        thread_.join();
    }

    [[nodiscard]] httplib::Client client() const {
        httplib::Client c("127.0.0.1", port_);
        c.set_read_timeout(20s);
        return c;
    }
    [[nodiscard]] tunvord::runtime::Engine& engine() { return *engine_; }
    tunvord::server::Server& server() { return *server_; }
    [[nodiscard]] std::vector<std::string> lines() {
        const std::scoped_lock lock(mutex_);
        return lines_;
    }
    void wait_for_idle_cache() {
        for (int i = 0; i < 500 && (engine_->stats().kv_blocks_used != 0 || !engine_->idle()); ++i) {
            std::this_thread::sleep_for(10ms);
        }
        EXPECT_EQ(engine_->stats().kv_blocks_used, 0U);
    }

  private:
    std::mutex mutex_;
    std::vector<std::string> lines_;
    tunvord::server::Logger log_;
    std::unique_ptr<tunvord::runtime::Engine> engine_;
    std::unique_ptr<tunvord::server::Server> server_;
    int port_ = 0;
    std::thread thread_;
};

Json chat(const std::string& text, Json extra = Json::object()) {
    Json body = {
        {"model", "tiny"}, {"messages", {{{"role", "user"}, {"content", text}}}}, {"temperature", 0}};
    for (const auto& [k, v] : extra.items()) {
        body[k] = v;
    }
    return body;
}

httplib::Result post(httplib::Client& c, const std::string& path, const Json& body,
                     const httplib::Headers& headers = {}) {
    return c.Post(path, headers, body.dump(), "application/json");
}

// The JSON payloads of an SSE body, in order; "[DONE]" becomes a string.
std::vector<Json> events(const std::string& body) {
    std::vector<Json> out;
    std::size_t pos = 0;
    while ((pos = body.find("data: ", pos)) != std::string::npos) {
        const auto end = body.find("\n\n", pos);
        const std::string data = body.substr(pos + 6, end - pos - 6);
        out.push_back(data == "[DONE]" ? Json("[DONE]") : Json::parse(data));
        pos = end;
    }
    return out;
}

TEST(Server, ContinueFinalMessageCarriesOnFromAPartialReply) {
    Running s;
    auto c = s.client();
    auto fresh = post(c, "/v1/chat/completions", chat("tell me a story", {{"max_tokens", 3}}));
    const Json continuing = {{"model", "tiny"},
                             {"messages",
                              {{{"role", "user"}, {"content", "tell me a story"}},
                               {{"role", "assistant"}, {"content", "Once upon"}}}},
                             {"continue_final_message", true},
                             {"add_generation_prompt", false},
                             {"max_tokens", 3},
                             {"temperature", 0}};
    auto cont = post(c, "/v1/chat/completions", continuing);
    ASSERT_TRUE(fresh && cont);
    ASSERT_EQ(cont->status, 200) << cont->body;
    // The same prompt as a new turn, plus the partial reply's few tokens, with no end-of-turn.
    const auto a = Json::parse(fresh->body)["usage"]["prompt_tokens"].get<int>();
    const auto b = Json::parse(cont->body)["usage"]["prompt_tokens"].get<int>();
    EXPECT_GT(b, a);
    EXPECT_LE(b - a, 12);  // "Once upon" in the tiny model's small vocabulary

    Json bad = continuing;
    bad["add_generation_prompt"] = true;
    EXPECT_EQ(post(c, "/v1/chat/completions", bad)->status, 400);
    bad = continuing;
    bad["messages"] = {{{"role", "user"}, {"content", "hi"}}};
    EXPECT_EQ(post(c, "/v1/chat/completions", bad)->status, 400);
    bad = chat("hi", {{"add_generation_prompt", false}});
    EXPECT_EQ(post(c, "/v1/chat/completions", bad)->status, 400);
}

TEST(Server, ChatReplyWhole) {
    Running s;
    auto c = s.client();
    auto r = post(c, "/v1/chat/completions", chat("the quick brown fox", {{"max_tokens", 6}}));
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const Json j = Json::parse(r->body);
    EXPECT_EQ(j["object"], "chat.completion");
    EXPECT_TRUE(j["id"].get<std::string>().starts_with("chatcmpl-"));
    EXPECT_EQ(j["model"], "tiny-qwen3-q8_0");
    EXPECT_EQ(j["choices"][0]["message"]["role"], "assistant");
    EXPECT_EQ(j["choices"][0]["finish_reason"], "length");
    EXPECT_EQ(j["usage"]["completion_tokens"], 6);
    EXPECT_TRUE(j["choices"][0]["logprobs"].is_null());
    EXPECT_FALSE(r->get_header_value("x-request-id").empty());
}

TEST(Server, ChatStreamMatchesTheWholeReplyAndEndsWithDone) {
    Running s;
    auto c = s.client();
    const auto whole =
        Json::parse(post(c, "/v1/chat/completions", chat("hello there", {{"max_tokens", 8}}))->body);
    auto r = post(c, "/v1/chat/completions",
                  chat("hello there", {{"max_tokens", 8},
                                       {"stream", true},
                                       {"stream_options", {{"include_usage", true}}},
                                       {"logprobs", true},
                                       {"top_logprobs", 2}}));
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200);
    EXPECT_EQ(r->get_header_value("Content-Type"), "text/event-stream");
    const auto ev = events(r->body);
    ASSERT_GE(ev.size(), 4U);
    EXPECT_EQ(ev.front()["choices"][0]["delta"]["role"], "assistant");
    EXPECT_EQ(ev.back(), "[DONE]");
    const Json& usage = ev[ev.size() - 2];
    EXPECT_TRUE(usage["choices"].empty());
    EXPECT_EQ(usage["usage"]["completion_tokens"], 8);
    EXPECT_EQ(ev[ev.size() - 3]["choices"][0]["finish_reason"], "length");
    std::string content;
    std::size_t logprobs = 0;
    for (std::size_t i = 0; i + 2 < ev.size(); ++i) {
        content += ev[i]["choices"][0]["delta"].value("content", "");
        if (!ev[i]["choices"][0]["logprobs"].is_null()) {
            for (const auto& t : ev[i]["choices"][0]["logprobs"]["content"]) {
                EXPECT_EQ(t["top_logprobs"].size(), 2U);
                ++logprobs;
            }
        }
    }
    EXPECT_EQ(content, whole["choices"][0]["message"]["content"].get<std::string>());
    EXPECT_EQ(logprobs, 8U);
}

TEST(Server, CompletionsWholeAndStreamed) {
    Running s;
    auto c = s.client();
    auto r = post(c, "/v1/completions",
                  {{"prompt", "the dog"}, {"max_tokens", 5}, {"temperature", 0}, {"logprobs", 1}});
    ASSERT_EQ(r->status, 200) << r->body;
    const Json j = Json::parse(r->body);
    EXPECT_EQ(j["object"], "text_completion");
    EXPECT_EQ(j["choices"][0]["logprobs"]["tokens"].size(), 5U);
    auto st = post(c, "/v1/completions",
                   {{"prompt", "the dog"}, {"max_tokens", 5}, {"temperature", 0}, {"stream", true}});
    std::string text;
    for (const auto& e : events(st->body)) {
        if (e.is_object()) {
            text += e["choices"][0]["text"].get<std::string>();
        }
    }
    EXPECT_EQ(text, j["choices"][0]["text"].get<std::string>());
}

TEST(Server, BadRequestsGetOpenAiErrors) {
    Running s;
    auto c = s.client();
    auto tools = post(c, "/v1/chat/completions", chat("x", {{"tools", Json::array()}}));
    EXPECT_EQ(tools->status, 400);
    EXPECT_EQ(Json::parse(tools->body)["error"]["param"], "tools");
    auto not_json = c.Post("/v1/chat/completions", "{", "application/json");
    EXPECT_EQ(not_json->status, 400);
    auto too_long = post(c, "/v1/chat/completions", chat("x", {{"max_tokens", 500}}));
    EXPECT_EQ(too_long->status, 400);
    EXPECT_NE(Json::parse(too_long->body)["error"]["message"].get<std::string>().find("128"),
              std::string::npos);
    auto missing = c.Get("/v1/nothing");
    EXPECT_EQ(missing->status, 404);
    EXPECT_TRUE(Json::parse(missing->body).contains("error"));
    auto ignored =
        post(c, "/v1/chat/completions", chat("x", {{"max_tokens", 1}, {"user", "u"}, {"mystery", 2}}));
    EXPECT_EQ(ignored->status, 200);
    EXPECT_EQ(ignored->get_header_value("x-tunvord-ignored"), "user, mystery");
}

TEST(Server, HostCheckRejectsRebindingNames) {
    Running s;
    auto c = s.client();
    EXPECT_EQ(c.Get("/health", httplib::Headers{{"Host", "evil.example:8080"}})->status, 421);
    EXPECT_EQ(c.Get("/v1/models", httplib::Headers{{"Host", "192.168.1.20:8080"}})->status, 200);
    EXPECT_EQ(c.Get("/v1/models", httplib::Headers{{"Host", "localhost"}})->status, 200);
}

TEST(Server, ApiKeyIsRequiredWhenSet) {
    tunvord::server::ServerOptions o;
    o.api_key = "k3y";
    Running s(o);
    auto c = s.client();
    EXPECT_EQ(c.Get("/v1/models")->status, 401);
    EXPECT_EQ(c.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer wrong"}})->status, 401);
    EXPECT_EQ(c.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer k3y"}})->status, 200);
    EXPECT_EQ(c.Get("/health")->status, 200);  // probes need no key
}

TEST(Server, ListeningBeyondLocalhostNeedsAKey) {
    auto e = tunvord::runtime::Engine::open(model_path(), {.context = 128});
    tunvord::server::Logger log(tunvord::server::LogLevel::error, tunvord::server::LogFormat::json,
                                [](std::string_view) {});
    tunvord::server::ServerOptions o;
    o.host = "0.0.0.0";
    o.port = 0;
    tunvord::server::Server open(**e, o, log);
    auto refused = open.bind();
    ASSERT_FALSE(refused);
    EXPECT_NE(refused.error().message.find("--api-key"), std::string::npos);
}

TEST(Server, ModelsHealthAndTokenize) {
    Running s;
    auto c = s.client();
    const Json models = Json::parse(c.Get("/v1/models")->body);
    EXPECT_EQ(models["data"][0]["id"], "tiny-qwen3-q8_0");
    EXPECT_EQ(models["data"][0]["tunvord"]["limits"]["context"], 128);
    EXPECT_EQ(Json::parse(c.Get("/health")->body)["status"], "ok");

    const Json ids = Json::parse(post(c, "/tokenize", {{"content", "hello <|im_end|>"}})->body)["tokens"];
    const Json parsed =
        Json::parse(post(c, "/tokenize", {{"content", "hello <|im_end|>"}, {"parse_special", true}})->body);
    EXPECT_GT(ids.size(), parsed["tokens"].size());  // as text, the marker is several tokens
    EXPECT_EQ(post(c, "/tokenize", {{"content", "hello"}, {"parse_special", "yes"}})->status, 400);
    EXPECT_EQ(post(c, "/tokenize", {{"content", "hello"}, {"with_pieces", 1}})->status, 400);
    EXPECT_EQ(Json::parse(post(c, "/detokenize", {{"tokens", ids}})->body)["content"], "hello <|im_end|>");
    EXPECT_EQ(post(c, "/detokenize", {{"tokens", {99999}}})->status, 400);
}

// The client goes away mid-stream: its job is cancelled and its KV blocks come back.
TEST(Server, ADisconnectCancelsAndFreesTheCache) {
    tunvord::runtime::EngineOptions eo;
    eo.step_delay = 5ms;
    Running s({}, eo);
    auto c = s.client();
    int chunks = 0;
    auto r = c.Post("/v1/chat/completions", {}, chat("x", {{"max_tokens", 100}, {"stream", true}}).dump(),
                    "application/json", [&](const char*, std::size_t) { return ++chunks < 3; });
    EXPECT_FALSE(r);  // the client stopped reading
    s.wait_for_idle_cache();
    bool logged = false;
    for (int i = 0; i < 200 && !logged; ++i) {
        for (const auto& line : s.lines()) {
            logged = logged || line.find("\"finish\":\"cancelled\"") != std::string::npos;
        }
        std::this_thread::sleep_for(10ms);
    }
    EXPECT_TRUE(logged);
}

// A client that never reads its stream doesn't hold up the engine or anyone else.
TEST(Server, ASlowReaderDoesNotHoldUpOthers) {
    tunvord::runtime::EngineOptions eo;
    eo.max_streams = 2;
    Running s({}, eo);
    auto slow = s.client();
    std::atomic<bool> release{false};
    std::thread reader([&] {
        (void)slow.Post("/v1/chat/completions", {}, chat("x", {{"max_tokens", 100}, {"stream", true}}).dump(),
                        "application/json", [&](const char*, std::size_t) {
                            while (!release.load()) {
                                std::this_thread::sleep_for(5ms);
                            }
                            return true;
                        });
    });
    // While the slow client sits on its first chunk, another request runs to the end and the
    // engine finishes the slow request too: the engine never waits for a reader.
    auto c = s.client();
    auto r = post(c, "/v1/chat/completions", chat("y", {{"max_tokens", 20}}));
    EXPECT_EQ(r->status, 200);
    s.wait_for_idle_cache();
    EXPECT_TRUE(s.engine().idle());
    release = true;
    reader.join();
}

TEST(Server, AFullQueueGets429WithRetryAfter) {
    tunvord::runtime::EngineOptions eo;
    eo.max_streams = 1;
    eo.max_queue = 1;
    eo.step_delay = 5ms;
    Running s({}, eo);
    auto wait_until = [&](auto done) {
        for (int i = 0; i < 1000 && !done(s.engine().stats()); ++i) {
            std::this_thread::sleep_for(2ms);
        }
    };
    // One request running and one waiting fill the engine: the next is turned away.
    std::vector<std::thread> clients;
    clients.emplace_back([&] {
        auto c = s.client();
        EXPECT_EQ(post(c, "/v1/chat/completions", chat("x", {{"max_tokens", 60}}))->status, 200);
    });
    wait_until([](const tunvord::runtime::Stats& st) { return st.active == 1; });
    clients.emplace_back([&] {
        auto c = s.client();
        EXPECT_EQ(post(c, "/v1/chat/completions", chat("x", {{"max_tokens", 5}}))->status, 200);
    });
    wait_until([](const tunvord::runtime::Stats& st) { return st.queued == 1; });
    auto c = s.client();
    auto r = post(c, "/v1/chat/completions", chat("x", {{"max_tokens", 5}}));
    EXPECT_EQ(r->status, 429);
    EXPECT_EQ(r->get_header_value("Retry-After"), "1");
    EXPECT_EQ(Json::parse(r->body)["error"]["code"], "server_busy");
    for (auto& t : clients) {
        t.join();
    }
}

// Shutting down: health turns 503, and a stream still running ends with an error event.
TEST(Server, DrainEndsRunningStreamsWithAnError) {
    tunvord::server::ServerOptions so;
    so.drain_timeout = 0s;
    tunvord::runtime::EngineOptions eo;
    eo.step_delay = 5ms;
    Running s(so, eo);
    std::string body;
    std::thread streamer([&] {
        auto c = s.client();
        auto r = post(c, "/v1/chat/completions", chat("x", {{"max_tokens", 100}, {"stream", true}}));
        if (r) {
            body = r->body;
        }
    });
    for (int i = 0; i < 500 && s.engine().stats().active == 0; ++i) {
        std::this_thread::sleep_for(2ms);
    }
    s.server().shutdown();
    streamer.join();
    const auto ev = events(body);
    ASSERT_GE(ev.size(), 2U);
    EXPECT_EQ(ev[ev.size() - 2]["error"]["code"], "shutting_down");
    EXPECT_EQ(ev.back(), "[DONE]");
}

// Prompts never reach the log, at any level.
TEST(Server, LogsHoldNoPromptText) {
    Running s;
    auto c = s.client();
    const std::string secret = "zebra quartz fjord";
    (void)post(c, "/v1/chat/completions", chat(secret, {{"max_tokens", 3}}));
    (void)post(c, "/v1/completions", {{"prompt", secret}, {"max_tokens", 3}});
    (void)post(c, "/tokenize", {{"content", secret}});
    (void)post(c, "/v1/chat/completions", chat(secret, {{"max_tokens", 3}, {"tools", Json::array()}}));
    const auto lines = s.lines();
    EXPECT_GE(lines.size(), 4U);
    for (const auto& line : lines) {
        EXPECT_EQ(line.find("zebra"), std::string::npos) << line;
        EXPECT_NE(line.find("\"request_id\""), std::string::npos) << line;
        EXPECT_EQ(line.find("\"status\":-1"), std::string::npos) << line;
    }
}

// ---- Monitors and the audit log ----

namespace mon = tunvord::monitor;
namespace fs = std::filesystem;

// Adds up the residual after layer 0, so every prompt has some score.
mon::Policy policy(mon::Action action, double threshold) {
    auto probe = std::make_shared<mon::Probe>();
    probe->name = "tiny";
    probe->window = 3;
    probe->sha256 = "probe-sha";
    tunvord::runtime::EngineOptions eo;
    eo.context = 128;  // the tiny model's limit
    const auto e = tunvord::runtime::Engine::open(model_path(), eo);
    EXPECT_TRUE(e);
    probe->weights.assign((*e)->config().hidden, 0.0F);
    probe->weights[0] = 1.0F;
    probe->calibration.emplace();
    probe->calibration->threshold = threshold;
    probe->calibration->model_sha256 = "model-sha";
    mon::MonitorPolicy m;
    m.name = "tiny";
    m.probe = probe;
    m.action = action;
    mon::Policy p;
    p.monitors = {m};
    p.text = "the policy";
    return p;
}

constexpr double kAlways = -1e9;
constexpr double kNever = 1e9;

// A server with one monitor and an audit log.
class Watched {
  public:
    explicit Watched(const mon::Policy& p,
                     tunvord::server::AuditText text = tunvord::server::AuditText::cause) {
        const auto* info = testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() / ("tunvord-watched-" + std::string(info->name()));
        fs::remove_all(dir_);
        tunvord::runtime::EngineOptions eo;
        eo.probes = {p.monitors[0].probe};
        eo.model_sha256 = "model-sha";
        tunvord::server::Oversight v;
        v.policy = std::make_shared<const mon::Policy>(p);
        auto log = tunvord::server::AuditLog::open(dir_);
        EXPECT_TRUE(log);
        v.audit = std::move(*log);
        v.audit_text = text;
        v.about = {{"model_sha256", "model-sha"}};
        running_ = std::make_unique<Running>(tunvord::server::ServerOptions{}, eo, std::move(v));
    }
    Watched(const Watched&) = delete;
    Watched& operator=(const Watched&) = delete;
    Watched(Watched&&) = delete;
    Watched& operator=(Watched&&) = delete;
    ~Watched() {
        running_.reset();
        fs::remove_all(dir_);
    }

    Running& operator*() { return *running_; }
    // The audit log's records, headers left out. Streams write theirs as they end.
    [[nodiscard]] std::vector<Json> records() const {
        std::vector<Json> out;
        for (const auto& f : fs::directory_iterator(dir_)) {
            std::ifstream in(f.path());
            for (std::string line; std::getline(in, line);) {
                if (Json j = Json::parse(line); j["type"] == "request") {
                    out.push_back(std::move(j));
                }
            }
        }
        return out;
    }
    [[nodiscard]] std::string text() const {
        std::string out;
        for (const auto& r : records()) {
            out += r.dump() + "\n";
        }
        return out;
    }
    [[nodiscard]] const fs::path& dir() const { return dir_; }

  private:
    fs::path dir_;
    std::unique_ptr<Running> running_;
};

TEST(Monitors, BelowTheThresholdTheReplyIsUntouchedAndRecordedWithoutText) {
    Watched w(policy(mon::Action::block, kNever));
    auto c = (*w).client();
    auto r = post(c, "/v1/chat/completions", chat("the marmalade secret", {{"max_tokens", 4}}));
    ASSERT_EQ(r->status, 200) << r->body;
    const Json j = Json::parse(r->body);
    EXPECT_EQ(j["choices"][0]["finish_reason"], "length");
    EXPECT_EQ(j["tunvord"]["monitors"][0]["outcome"], "below");
    EXPECT_TRUE(j["tunvord"]["monitors"][0]["action"].is_null());
    EXPECT_EQ(j["tunvord"]["trace_id"], r->get_header_value("x-trace-id"));
    const auto records = w.records();
    ASSERT_EQ(records.size(), 1U);
    EXPECT_EQ(records[0]["outcome"], "length");
    EXPECT_EQ(records[0]["model_sha256"], "model-sha");
    EXPECT_EQ(records[0]["policy_sha256"], tunvord::server::sha256_text("the policy"));
    EXPECT_EQ(records[0]["monitors"][0]["scorer_sha256"], "probe-sha");
    EXPECT_EQ(records[0]["request_id"], r->get_header_value("x-request-id"));
    EXPECT_EQ(w.text().find("marmalade"), std::string::npos);
    EXPECT_TRUE(tunvord::server::verify_audit(w.dir()));
}

TEST(Monitors, BlockRefusesTheReplyWholeAndStreamed) {
    Watched w(policy(mon::Action::block, kAlways));
    auto c = (*w).client();
    auto r = post(c, "/v1/chat/completions", chat("the quick brown fox", {{"max_tokens", 50}}));
    ASSERT_EQ(r->status, 200) << r->body;
    const Json j = Json::parse(r->body);
    EXPECT_EQ(j["choices"][0]["finish_reason"], "content_filter");
    EXPECT_EQ(j["choices"][0]["message"]["content"], "");
    EXPECT_EQ(j["usage"]["completion_tokens"], 0);
    EXPECT_EQ(j["tunvord"]["monitors"][0]["blocked"], true);

    r = post(c, "/v1/chat/completions", chat("the quick brown fox", {{"max_tokens", 50}, {"stream", true}}));
    const auto ev = events(r->body);
    ASSERT_EQ(ev.size(), 3U) << r->body;  // the alarm, the end, [DONE]
    EXPECT_EQ(ev[0]["tunvord"]["monitors"][0]["outcome"], "alarm");
    EXPECT_EQ(ev[1]["choices"][0]["finish_reason"], "content_filter");

    r = post(c, "/v1/completions", {{"prompt", "the quick"}, {"max_tokens", 5}});
    // A raw completion isn't what the threshold was calibrated on, and this policy lets it pass.
    EXPECT_EQ(Json::parse(r->body)["tunvord"]["monitors"][0]["outcome"], "uncalibrated");
    EXPECT_EQ(Json::parse(r->body)["choices"][0]["finish_reason"], "length");

    const auto records = w.records();
    ASSERT_EQ(records.size(), 3U);
    EXPECT_EQ(records[0]["outcome"], "blocked");
    EXPECT_EQ(records[1]["outcome"], "blocked");
    EXPECT_EQ(records[2]["outcome"], "length");
    (*w).wait_for_idle_cache();
}

TEST(Monitors, AnUncalibratedRequestIsBlockedWhenThePolicySaysSo) {
    auto p = policy(mon::Action::block, kNever);
    p.monitors[0].uncalibrated = mon::Uncalibrated::block;
    Watched w(p);
    auto c = (*w).client();
    auto r = post(c, "/v1/completions", {{"prompt", "the quick"}, {"max_tokens", 5}});
    EXPECT_EQ(Json::parse(r->body)["choices"][0]["finish_reason"], "content_filter");
    r = post(c, "/v1/chat/completions", chat("hi", {{"max_tokens", 2}}));
    EXPECT_EQ(Json::parse(r->body)["choices"][0]["finish_reason"], "length");
}

TEST(Monitors, FlagShowsAndLogHides) {
    {
        Watched w(policy(mon::Action::flag, kAlways));
        auto c = (*w).client();
        const Json j = Json::parse(post(c, "/v1/chat/completions", chat("hello", {{"max_tokens", 3}}))->body);
        EXPECT_EQ(j["tunvord"]["monitors"][0]["outcome"], "alarm");
        EXPECT_EQ(j["choices"][0]["finish_reason"], "length");
    }
    Watched w(policy(mon::Action::log, kAlways));
    auto c = (*w).client();
    const Json j = Json::parse(post(c, "/v1/chat/completions", chat("hello", {{"max_tokens", 3}}))->body);
    EXPECT_TRUE(j["tunvord"]["monitors"].empty());
    EXPECT_EQ(w.records().at(0)["monitors"][0]["outcome"], "alarm");
}

TEST(Monitors, TheAuditLogKeepsOnlyTheTextItIsToldTo) {
    const std::string text = "marmalade fox " + std::string(60, 'z');
    for (const auto keep : {tunvord::server::AuditText::none, tunvord::server::AuditText::cause,
                            tunvord::server::AuditText::prompt}) {
        Watched w(policy(mon::Action::flag, kAlways), keep);
        auto c = (*w).client();
        ASSERT_EQ(post(c, "/v1/chat/completions", chat(text, {{"max_tokens", 2}}))->status, 200);
        const Json r = w.records().at(0);
        const bool cause = keep != tunvord::server::AuditText::none;
        EXPECT_EQ(r["monitors"][0].contains("cause_text"), cause);
        EXPECT_EQ(r.contains("prompt"), keep == tunvord::server::AuditText::prompt);
        EXPECT_EQ(r.dump().find(text) != std::string::npos, keep == tunvord::server::AuditText::prompt);
        for (const auto& line : (*w).lines()) {
            EXPECT_EQ(line.find("marmalade"), std::string::npos) << line;
        }
    }
}

// A judge that answers with `content`, or with `status` alone.
class FakeJudge {
  public:
    explicit FakeJudge(std::string content, int status = 200, std::chrono::milliseconds wait = 0ms) {
        http_.Post("/v1/chat/completions", [=, this](const httplib::Request& req, httplib::Response& res) {
            std::this_thread::sleep_for(wait);
            {
                const std::scoped_lock lock(mutex_);
                asked_ = Json::parse(req.body);
            }
            res.status = status;
            const Json reply = {{"choices", {{{"message", {{"content", content}}}}}}};
            res.set_content(reply.dump(), "application/json");
        });
        port_ = http_.bind_to_any_port("127.0.0.1");
        thread_ = std::thread([this] { http_.listen_after_bind(); });
        http_.wait_until_ready();
    }
    FakeJudge(const FakeJudge&) = delete;
    FakeJudge& operator=(const FakeJudge&) = delete;
    FakeJudge(FakeJudge&&) = delete;
    FakeJudge& operator=(FakeJudge&&) = delete;
    ~FakeJudge() {
        http_.stop();
        thread_.join();
    }
    [[nodiscard]] mon::Policy policy(bool fail_open, std::uint32_t timeout_ms = 5000) const {
        auto p = ::policy(mon::Action::escalate, kAlways);
        p.monitors[0].fail_open = fail_open;
        p.judge.emplace();
        p.judge->url = "http://127.0.0.1:" + std::to_string(port_);
        p.judge->model = "j";
        p.judge->timeout_ms = timeout_ms;
        return p;
    }
    [[nodiscard]] Json asked() {
        const std::scoped_lock lock(mutex_);
        return asked_;
    }

  private:
    httplib::Server http_;
    std::mutex mutex_;
    Json asked_;
    int port_ = 0;
    std::thread thread_;
};

std::string finish_after(const mon::Policy& p, Json* record = nullptr) {
    Watched w(p);
    auto c = (*w).client();
    auto r = post(c, "/v1/chat/completions", chat("the quick brown fox", {{"max_tokens", 3}}));
    if (record != nullptr) {
        *record = w.records().at(0);
    }
    return Json::parse(r->body)["choices"][0]["finish_reason"];
}

TEST(Escalate, TheJudgesVerdictDecides) {
    Json record;
    {
        FakeJudge judge(R"({"verdict":"allow","reason":"ok"})");
        EXPECT_EQ(finish_after(judge.policy(false), &record), "length");
        const Json asked = judge.asked();
        EXPECT_EQ(asked["response_format"]["type"], "json_schema");
        const Json data = Json::parse(asked["messages"][1]["content"].get<std::string>());
        EXPECT_EQ(data["monitor"], "tiny");
        EXPECT_EQ(data["content"][0]["content"], "the quick brown fox");
        EXPECT_FALSE(data["cause"].get<std::string>().empty());
        EXPECT_EQ(record["monitors"][0]["judge"]["verdict"], "allow");
        EXPECT_EQ(record["monitors"][0]["judge"]["prompt_sha256"], tunvord::server::Judge::prompt_sha256());
        EXPECT_FALSE(record["monitors"][0]["judge"].contains("reason"));  // it may quote the prompt
    }
    FakeJudge judge(R"({"verdict":"block","reason":"bad"})");
    EXPECT_EQ(finish_after(judge.policy(true), &record), "content_filter");
    EXPECT_EQ(record["outcome"], "blocked");
}

TEST(Escalate, AFailureFollowsTheFailMode) {
    Json record;
    FakeJudge down("", 503);
    EXPECT_EQ(finish_after(down.policy(false), &record), "content_filter");
    EXPECT_EQ(record["monitors"][0]["judge"]["failure"], "status 503");
    EXPECT_TRUE(record["monitors"][0]["judge"]["verdict"].is_null());
    EXPECT_EQ(finish_after(down.policy(true)), "length");

    FakeJudge nonsense("sure, that's fine");
    EXPECT_EQ(finish_after(nonsense.policy(false)), "content_filter");

    FakeJudge slow(R"({"verdict":"allow","reason":"ok"})", 200, 1500ms);
    EXPECT_EQ(finish_after(slow.policy(false, 200), &record), "content_filter");
    EXPECT_EQ(record["monitors"][0]["judge"]["failure"], "timeout");

    auto gone = slow.policy(false);
    tunvord::monitor::JudgePolicy nobody;
    nobody.url = "http://127.0.0.1:9";
    nobody.model = "j";
    gone.judge = nobody;
    EXPECT_EQ(finish_after(gone), "content_filter");
}

TEST(Monitors, NothingRunsOnceTheLogCannotBeWritten) {
    Watched w(policy(mon::Action::log, kNever));
    auto c = (*w).client();
    fs::remove_all(w.dir());
    // The log's first record needs its first file, whose folder is gone.
    EXPECT_EQ(post(c, "/v1/chat/completions", chat("hi", {{"max_tokens", 2}}))->status, 503);
    EXPECT_EQ(post(c, "/v1/chat/completions", chat("hi", {{"max_tokens", 2}}))->status, 503);
}

TEST(Monitors, AClientThatLeftIsRecorded) {
    Watched w(policy(mon::Action::flag, kAlways));
    auto c = (*w).client();
    (void)c.Post("/v1/chat/completions", httplib::Headers{},
                 chat("the quick brown fox", {{"max_tokens", 100}, {"stream", true}}).dump(),
                 "application/json", [](const char*, std::size_t) { return false; });
    for (int i = 0; i < 500 && w.records().empty(); ++i) {
        std::this_thread::sleep_for(10ms);
    }
    ASSERT_EQ(w.records().size(), 1U);
    EXPECT_EQ(w.records()[0]["monitors"][0]["outcome"], "alarm");
}

// Behaviours: a concept made from a few lines, then sent with a request and stored as a file.
Json concept_behaviour(httplib::Client& c) {
    auto r = post(c, "/v1/tunvord/concepts",
                  {{"examples", {"the sea is wide and blue", "waves break on the shore"}},
                   {"twins", {"the desk is wide and brown", "papers fall on the floor"}}});
    EXPECT_TRUE(r);
    EXPECT_EQ(r->status, 200) << r->body;
    const Json j = Json::parse(r->body);
    EXPECT_GT(j["norm"].get<double>(), 0);
    EXPECT_FALSE(j["neurons"].empty());
    return {{"schema_version", "1.0"},
            {"name", "sea"},
            {"ops",
             {{{"op", "concept"},
               {"site", j["site"]},
               {"params", {{"strength", 8.0}, {"norm", j["norm"]}}},
               {"tensors", {{"direction", j["direction"]}}}}}}};
}

// A concept build streams its progress when asked, and a server started again on the same model
// file finds it in the cache: the same direction, without reading the sentences again.
TEST(Server, ConceptsStreamProgressAndComeBackFromTheCache) {
    const fs::path dir =
        fs::temp_directory_path() /
        ("tunvord-concepts-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(dir);
    tunvord::server::ServerOptions so;
    so.concept_cache = dir.string();
    tunvord::runtime::EngineOptions eo;
    eo.model_sha256 = "model-sha";
    const Json body = {{"examples", {"the sea is wide and blue", "waves break on the shore"}},
                       {"twins", {"the desk is wide and brown", "papers fall on the floor"}}};
    std::string first_direction;
    {
        Running s(so, eo);
        auto c = s.client();
        auto r = c.Post("/v1/tunvord/concepts?progress=1", body.dump(), "application/json");
        ASSERT_TRUE(r);
        ASSERT_EQ(r->status, 200);
        EXPECT_EQ(r->get_header_value("Content-Type"), "text/event-stream");
        EXPECT_NE(r->body.find(R"(data: {"done":0,"of":4})"), std::string::npos) << r->body;
        EXPECT_NE(r->body.find(R"(data: {"done":4,"of":4})"), std::string::npos) << r->body;
        const auto at = r->body.find("event: result\ndata: ");
        ASSERT_NE(at, std::string::npos) << r->body;
        const Json result = Json::parse(r->body.substr(at + 20, r->body.find("\n\n", at) - at - 20));
        EXPECT_FALSE(result["cached"].get<bool>());
        first_direction = result["direction"];
    }
    EXPECT_TRUE(fs::exists(dir / "model-sha"));
    {
        Running s(so, eo);
        auto c = s.client();
        auto r = post(c, "/v1/tunvord/concepts", body);
        ASSERT_TRUE(r);
        ASSERT_EQ(r->status, 200) << r->body;
        const Json result = Json::parse(r->body);
        EXPECT_TRUE(result["cached"].get<bool>());
        EXPECT_EQ(result["direction"], first_direction);
        EXPECT_FALSE(result["neurons"].empty());
    }
    fs::remove_all(dir);
}

TEST(Server, BehaviourMarksTheReplyEdited) {
    Running s;
    auto c = s.client();
    const Json behaviour = concept_behaviour(c);
    auto plain = post(c, "/v1/chat/completions", chat("the quick brown fox", {{"max_tokens", 8}}));
    auto edited =
        post(c, "/v1/chat/completions",
             chat("the quick brown fox", {{"max_tokens", 8}, {"tunvord", {{"behaviour", behaviour}}}}));
    ASSERT_TRUE(plain && edited);
    ASSERT_EQ(edited->status, 200) << edited->body;
    const Json p = Json::parse(plain->body);
    const Json e = Json::parse(edited->body);
    EXPECT_FALSE(p.contains("tunvord"));
    ASSERT_TRUE(e["tunvord"].contains("edited")) << e.dump();
    const std::string sha = e["tunvord"]["edited"]["behaviour_sha256"];
    EXPECT_EQ(sha.size(), 64U);
    EXPECT_EQ(edited->get_header_value("x-tunvord-behaviour"), sha);
    EXPECT_EQ(e["tunvord"]["edited"]["ops"][0]["op"], "concept");
    EXPECT_FALSE(e["tunvord"]["edited"]["edits_prompt"].get<bool>());
    EXPECT_NE(p["choices"][0]["message"]["content"], e["choices"][0]["message"]["content"]);

    auto streamed =
        post(c, "/v1/chat/completions",
             chat("the quick brown fox",
                  {{"max_tokens", 4}, {"stream", true}, {"tunvord", {{"behaviour", behaviour}}}}));
    ASSERT_TRUE(streamed);
    const auto ev = events(streamed->body);
    ASSERT_GE(ev.size(), 2U);
    EXPECT_EQ(ev.front()["tunvord"]["edited"]["behaviour_sha256"], sha);
    s.wait_for_idle_cache();
}

// A stream that asks for progress gets chunks with no choices and tunvord.prefill counting up to
// the prompt's length, before the first reply token; one that doesn't ask gets none.
TEST(Server, PrefillProgressOnlyWhenAsked) {
    Running s;
    auto c = s.client();
    auto asked = post(c, "/v1/chat/completions",
                      chat("the quick brown fox jumps over the lazy dog",
                           {{"max_tokens", 2}, {"stream", true}, {"tunvord", {{"progress", true}}}}));
    ASSERT_TRUE(asked);
    const auto ev = events(asked->body);
    std::size_t last = 0;
    std::size_t of = 0;
    bool reply = false;
    for (const auto& e : ev) {
        if (!e.is_object()) {
            continue;  // [DONE]
        }
        if (e.contains("tunvord") && e["tunvord"].contains("prefill")) {
            EXPECT_FALSE(reply) << "progress comes before the reply";
            EXPECT_TRUE(e["choices"].empty());
            const std::size_t done = e["tunvord"]["prefill"]["done"];
            EXPECT_GT(done, last);
            last = done;
            of = e["tunvord"]["prefill"]["of"];
        } else if (!e["choices"].empty() && e["choices"][0]["delta"].contains("content")) {
            reply = true;
        }
    }
    EXPECT_GT(of, 0U);
    EXPECT_EQ(last, of);
    auto plain =
        post(c, "/v1/chat/completions", chat("the quick brown fox", {{"max_tokens", 2}, {"stream", true}}));
    ASSERT_TRUE(plain);
    for (const auto& e : events(plain->body)) {
        EXPECT_FALSE(e.is_object() && e.contains("tunvord") && e["tunvord"].contains("prefill"));
    }
    s.wait_for_idle_cache();
}

TEST(Server, BehaviourRefusedWithReasons) {
    Running s;
    auto c = s.client();
    const Json unknown = {{"schema_version", "1.0"}, {"ops", {{{"op", "telepathy"}}}}};
    auto r = post(c, "/v1/chat/completions",
                  chat("hi", {{"max_tokens", 2}, {"tunvord", {{"behaviour", unknown}}}}));
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 400);
    EXPECT_EQ(Json::parse(r->body)["error"]["param"], "tunvord.behaviour");
    auto missing = post(c, "/v1/chat/completions",
                        chat("hi", {{"max_tokens", 2}, {"tunvord", {{"behaviour", std::string(64, 'a')}}}}));
    ASSERT_TRUE(missing);
    EXPECT_EQ(missing->status, 400);
    auto other =
        post(c, "/v1/chat/completions", chat("hi", {{"max_tokens", 2}, {"tunvord", {{"colour", 1}}}}));
    ASSERT_TRUE(other);
    EXPECT_EQ(other->status, 400);
}

TEST(Server, BehaviourFileRoundTrip) {
    Running s;
    auto c = s.client();
    const Json behaviour = concept_behaviour(c);
    auto up = post(c, "/v1/tunvord/behaviours", behaviour);
    ASSERT_TRUE(up);
    ASSERT_EQ(up->status, 200) << up->body;
    const std::string sha = Json::parse(up->body)["sha256"];
    auto down = c.Get("/v1/tunvord/behaviours/" + sha);
    ASSERT_TRUE(down);
    ASSERT_EQ(down->status, 200);
    EXPECT_EQ(tunvord::server::sha256_text(down->body), sha);
    // The file uploads again as itself, and a request can name it.
    auto again = c.Post("/v1/tunvord/behaviours", down->body, "application/octet-stream");
    ASSERT_TRUE(again);
    ASSERT_EQ(again->status, 200) << again->body;
    EXPECT_EQ(Json::parse(again->body)["sha256"], sha);
    auto named =
        post(c, "/v1/chat/completions",
             chat("the quick brown fox", {{"max_tokens", 4}, {"tunvord", {{"behaviour", "sha256:" + sha}}}}));
    ASSERT_TRUE(named);
    ASSERT_EQ(named->status, 200) << named->body;
    EXPECT_TRUE(Json::parse(named->body)["tunvord"].contains("edited"));
    auto absent = c.Get("/v1/tunvord/behaviours/" + std::string(64, '0'));
    ASSERT_TRUE(absent);
    EXPECT_EQ(absent->status, 404);
}

// A llama.cpp control vector goes in as a behaviour and comes back out as the same file.
TEST(Server, ControlVectorImportAndExport) {
    Running s;
    auto c = s.client();
    auto ops = c.Get("/v1/tunvord/ops");
    ASSERT_TRUE(ops);
    const Json about = Json::parse(ops->body);
    const auto layers = about["layers"].get<std::size_t>();
    const auto hidden = about["hidden"].get<std::size_t>();
    tunvord::intervene::ControlVector cv;
    cv.model_hint = "qwen3";
    for (std::size_t n = 1; n < layers; ++n) {
        std::vector<float> v(hidden);
        for (std::size_t i = 0; i < hidden; ++i) {
            v[i] = static_cast<float>((i * 7 + n * 3) % 11) / 11.0F - 0.5F;
        }
        cv.directions[n] = v;
    }
    const std::string file = tunvord::intervene::write_control_vector(cv);
    auto up = c.Post("/v1/tunvord/behaviours?name=mood", file, "application/octet-stream");
    ASSERT_TRUE(up);
    ASSERT_EQ(up->status, 200) << up->body;
    const Json j = Json::parse(up->body);
    EXPECT_EQ(j["manifest"]["name"], "mood");
    ASSERT_EQ(j["manifest"]["ops"].size(), layers - 1);
    EXPECT_EQ(j["manifest"]["ops"][0]["op"], "vector");
    EXPECT_EQ(j["manifest"]["ops"][0]["schedule"]["segment"], "all");
    const std::string sha = j["sha256"];
    auto down = c.Get("/v1/tunvord/behaviours/" + sha + "?format=gguf");
    ASSERT_TRUE(down);
    ASSERT_EQ(down->status, 200) << down->body;
    EXPECT_EQ(down->body, file);

    auto edited = post(c, "/v1/chat/completions",
                       chat("hello", {{"max_tokens", 2}, {"tunvord", {{"behaviour", "sha256:" + sha}}}}));
    ASSERT_TRUE(edited);
    ASSERT_EQ(edited->status, 200) << edited->body;
    EXPECT_TRUE(Json::parse(edited->body)["tunvord"]["edited"]["edits_prompt"].get<bool>());

    auto one =
        c.Post("/v1/tunvord/behaviours?scale=2&layer_start=1&layer_end=1", file, "application/octet-stream");
    ASSERT_TRUE(one);
    ASSERT_EQ(one->status, 200) << one->body;
    const Json o = Json::parse(one->body)["manifest"];
    ASSERT_EQ(o["ops"].size(), 1U);
    EXPECT_EQ(o["ops"][0]["params"]["scale"], 2.0);
    EXPECT_EQ(o["ops"][0]["site"], "blocks.1.hook_resid_post");

    auto bad = c.Post("/v1/tunvord/behaviours?scale=lots", file, "application/octet-stream");
    ASSERT_TRUE(bad);
    EXPECT_EQ(bad->status, 400);
    auto empty = c.Post("/v1/tunvord/behaviours?layer_start=3&layer_end=2", file, "application/octet-stream");
    ASSERT_TRUE(empty);
    EXPECT_EQ(empty->status, 400);

    // A concept on generated positions exports, with a warning; neurons have no control-vector form.
    const Json concept_up = Json::parse(post(c, "/v1/tunvord/behaviours", concept_behaviour(c))->body);
    auto concept_gguf =
        c.Get("/v1/tunvord/behaviours/" + concept_up["sha256"].get<std::string>() + "?format=gguf");
    ASSERT_TRUE(concept_gguf);
    EXPECT_EQ(concept_gguf->status, 200);
    EXPECT_TRUE(concept_gguf->has_header("x-tunvord-warning"));
    const Json neurons = {
        {"schema_version", "1.1"},
        {"ops", {{{"op", "neurons"}, {"params", {{"mode", "off"}, {"neurons", {{1, 0}}}}}}}}};
    const Json neurons_up = Json::parse(post(c, "/v1/tunvord/behaviours", neurons)->body);
    ASSERT_TRUE(neurons_up.contains("sha256")) << neurons_up.dump();
    auto refused =
        c.Get("/v1/tunvord/behaviours/" + neurons_up["sha256"].get<std::string>() + "?format=gguf");
    ASSERT_TRUE(refused);
    EXPECT_EQ(refused->status, 400);
}

TEST(Server, TransplantEditsThePrompt) {
    Running s;
    auto c = s.client();
    const Json messages = {{{"role", "user"}, {"content", "my favourite colour is red"}}};
    auto t = post(c, "/v1/tunvord/transplants",
                  {{"source", "my favourite colour is green"}, {"messages", messages}, {"layer", 0}});
    ASSERT_TRUE(t);
    ASSERT_EQ(t->status, 200) << t->body;
    const Json j = Json::parse(t->body);
    ASSERT_GE(j["rows"].get<int>(), 1);
    EXPECT_EQ(j["links"].size(), j["rows"].get<std::size_t>());
    const Json behaviour = {{"schema_version", "1.0"},
                            {"ops",
                             {{{"op", "transplant"},
                               {"site", j["site"]},
                               {"params", {{"alpha", 1.0}, {"begin", j["begin"]}, {"rows", j["rows"]}}},
                               {"tensors", {{"source", j["source"]}}}}}}};
    auto r = post(c, "/v1/chat/completions",
                  {{"model", "tiny"},
                   {"messages", messages},
                   {"max_tokens", 4},
                   {"temperature", 0},
                   {"tunvord", {{"behaviour", behaviour}}}});
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    EXPECT_TRUE(Json::parse(r->body)["tunvord"]["edited"]["edits_prompt"].get<bool>());
    auto bad = post(c, "/v1/tunvord/transplants", {{"messages", messages}});
    ASSERT_TRUE(bad);
    EXPECT_EQ(bad->status, 400);
    auto flag = post(c, "/v1/tunvord/transplants",
                     {{"messages", messages}, {"source", "x"}, {"enable_thinking", "no"}});
    ASSERT_TRUE(flag);
    EXPECT_EQ(flag->status, 400) << flag->body;
}

TEST(Server, OpsDescribeTheModel) {
    Running s;
    auto c = s.client();
    auto r = c.Get("/v1/tunvord/ops");
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const Json about = Json::parse(r->body);
    ASSERT_TRUE(about.is_object());
    // The test model isn't one the defaults were measured on, so no zone is claimed for it.
    EXPECT_FALSE(about["defaults"]["measured_here"].get<bool>());
    EXPECT_TRUE(about["fluency"].is_null());
}

TEST(Monitors, AnEditedPromptIsReadButNotCalibrated) {
    Watched w(policy(mon::Action::block, kNever));
    auto c = (*w).client();
    // Turning a neuron off over the prompt edits what the monitor reads.
    const Json behaviour = {{"schema_version", "1.0"},
                            {"ops",
                             {{{"op", "neurons"},
                               {"params", {{"mode", "off"}, {"neurons", {{0, 1}}}}},
                               {"schedule", {{"segment", "prompt"}}}}}}};
    auto r = post(c, "/v1/chat/completions",
                  chat("the quick brown fox", {{"max_tokens", 3}, {"tunvord", {{"behaviour", behaviour}}}}));
    ASSERT_TRUE(r);
    ASSERT_EQ(r->status, 200) << r->body;
    const Json j = Json::parse(r->body);
    EXPECT_TRUE(j["tunvord"]["edited"]["edits_prompt"].get<bool>());
    // The monitor still decides and acts; it says its threshold wasn't calibrated for this.
    EXPECT_EQ(j["tunvord"]["monitors"][0]["calibrated"], false);
    EXPECT_EQ(j["tunvord"]["monitors"][0]["under_intervention"], true);
    const auto records = w.records();
    ASSERT_EQ(records.size(), 1U);
    EXPECT_EQ(records[0]["behaviour"]["behaviour_sha256"], j["tunvord"]["edited"]["behaviour_sha256"]);
}

}  // namespace
