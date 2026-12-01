// The server end to end: a real listener on a free port, the tiny model, and cpp-httplib's client.
#include "tunvord/server/server.hpp"

#include <httplib.h>

#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using tunvord::server::Json;

std::string model_path() { return std::string(TUNVORD_FIXTURES) + "/tiny-qwen3-q8_0.gguf"; }

// An engine, a server on a free port, and every log line it writes.
class Running {
  public:
    explicit Running(tunvord::server::ServerOptions so = {}, tunvord::runtime::EngineOptions eo = {})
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
        server_ = std::make_unique<tunvord::server::Server>(*engine_, so, log_);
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

}  // namespace
