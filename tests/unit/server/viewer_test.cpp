// The viewer API: the hub's events, the system sampler on a fake /proc and /sys, and the observe
// listener over HTTP.
#include "tunvord/server/viewer.hpp"

#include <httplib.h>

#include <gtest/gtest.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "tunvord/server/qr.hpp"
#include "tunvord/server/server.hpp"

namespace {

using namespace std::chrono_literals;
using tunvord::server::Hub;
using tunvord::server::Json;
namespace fs = std::filesystem;
namespace sv = tunvord::server;

// The messages a subscriber has now: (event, data).
std::vector<std::pair<std::string, Json>> drain(Hub::Subscriber& s) {
    std::vector<std::pair<std::string, Json>> out;
    while (auto text = s.next(0ms)) {
        // A message may carry a gap and an event.
        std::string_view rest = *text;
        while (!rest.empty()) {
            const auto end = rest.find("\n\n");
            const std::string_view one = rest.substr(0, end);
            const auto data = one.find("\ndata: ");
            out.emplace_back(std::string(one.substr(7, data - 7)), Json::parse(one.substr(data + 7)));
            rest.remove_prefix(end + 2);
        }
    }
    return out;
}

sv::RequestStart start(const std::string& id) {
    return {id, "r-" + id, "/v1/chat/completions", true, "127.0.0.1", "curl/8", "Hello there", 12, nullptr};
}

TEST(Hub, HelloCarriesTheSchemaEngineAndRecentRequests) {
    sv::EngineInfo info;
    info.version = "0.3.0";
    info.model = "m";
    info.file_type = "Q8_0";
    info.isa = "avx2";
    info.threads = 4;
    Hub hub(info);
    hub.request_started(start("a"));
    auto s = hub.subscribe("127.0.0.1", "browser");
    auto msgs = drain(*s);
    ASSERT_GE(msgs.size(), 1U);
    EXPECT_EQ(msgs[0].first, "hello");
    const Json& hello = msgs[0].second;
    EXPECT_EQ(hello["schema"], "1.4");
    EXPECT_EQ(hello["engine"]["access"], "local");
    EXPECT_EQ(hello["engine"]["backend"], "cpu");
    EXPECT_EQ(hello["engine"]["file_type"], "Q8_0");
    ASSERT_EQ(hello["requests"].size(), 1U);
    EXPECT_EQ(hello["requests"][0]["prompt"], "Hello there");
    EXPECT_TRUE(hello["system"].is_null());
    EXPECT_EQ(hello["clients"]["viewers"].size(), 1U);
}

TEST(Hub, ARequestGoesFromStartedToFinishedWithItsBadge) {
    Hub hub({});
    auto s = hub.subscribe("127.0.0.1", "browser");
    (void)drain(*s);
    hub.request_started(start("a"));
    Json monitors = Json::array({{{"name", "injection"}, {"action", "flag"}, {"cause_text", "IGNORE"}}});
    hub.request_read("a", monitors, true, false);
    hub.request_text("a", "Hi", 1);
    hub.request_finished("a", "stop", {12, 3, 0});
    auto msgs = drain(*s);
    std::vector<std::string> phases;
    for (const auto& [event, data] : msgs) {
        if (event == "request") {
            phases.push_back(data["phase"]);
        }
    }
    EXPECT_EQ(phases, (std::vector<std::string>{"started", "read", "progress", "finished"}));
    const Json& done = msgs.back().second["request"];
    EXPECT_EQ(done["badge"], "flagged");
    EXPECT_EQ(done["status"], "stop");
    EXPECT_EQ(done["completion_tokens"], 3);
    EXPECT_EQ(done["reply"], "Hi");
    EXPECT_TRUE(done.contains("ttft_ms"));
}

TEST(Hub, LabelsGoToTheFileWithTheVersionsAndTextOnlyWhenAsked) {
    sv::EngineInfo info;
    info.model = "tiny";
    info.policy_sha256 = "policy-sha";
    info.monitors = Json::array({{{"name", "injection"}, {"scorer_sha256", "probe-sha"}}});
    Hub hub(info);
    hub.request_started(start("a"));
    hub.request_read("a", Json::array({{{"name", "injection"}, {"outcome", "alarm"}, {"score", 0.9}}}), true,
                     false);
    EXPECT_FALSE(hub.label("a", "false_alarm", false));  // no file yet: labelling is off

    const auto file = std::filesystem::temp_directory_path() / "tunvord-labels-test" / "labels.jsonl";
    std::filesystem::remove_all(file.parent_path());
    hub.set_labels(file);
    EXPECT_FALSE(hub.label("a", "spam", false));
    EXPECT_FALSE(hub.label("nobody", "false_alarm", false));
    auto s = hub.subscribe("127.0.0.1", "browser");
    (void)drain(*s);
    ASSERT_TRUE(hub.label("a", "false_alarm", false));
    ASSERT_TRUE(hub.label("a", "missed_attack", true));
    std::ifstream in(file);
    std::string first;
    std::string second;
    std::getline(in, first);
    std::getline(in, second);
    const Json a = Json::parse(first);
    const Json b = Json::parse(second);
    EXPECT_EQ(a["label"], "false_alarm");
    EXPECT_EQ(a["policy_sha256"], "policy-sha");
    EXPECT_EQ(a["monitors"][0]["scorer_sha256"], "probe-sha");
    EXPECT_EQ(a["monitors"][0]["outcome"], "alarm");
    EXPECT_FALSE(a.contains("text"));
    EXPECT_EQ(b["text"], "Hello there");
    EXPECT_EQ(hub.requests()["requests"][0]["label"], "missed_attack");
    const auto msgs = drain(*s);
    ASSERT_FALSE(msgs.empty());
    EXPECT_EQ(msgs.back().second["phase"], "labelled");
    std::filesystem::remove_all(file.parent_path());
}

TEST(Hub, BlockedAndEscalatedOutrankFlagged) {
    Hub hub({});
    hub.request_started(start("a"));
    hub.request_read("a", Json::array({{{"action", "flag"}}}), true, true);
    auto b = start("b");
    b.user_agent = "openai-python/2";  // the same address, another client
    hub.request_started(b);
    hub.request_read("b", Json::array({{{"action", "flag"}}, {{"action", "escalate"}}}), true, false);
    hub.request_finished("a", "blocked", {});
    hub.request_finished("b", "stop", {});
    const Json list = hub.requests()["requests"];
    EXPECT_EQ(list[0]["badge"], "escalated");
    EXPECT_EQ(list[1]["badge"], "blocked");
    hub.system_sample({{"t", 1}});
    const Json hour = hub.system()["samples"][0]["last_hour"];
    EXPECT_EQ(hour["requests"], 2);
    EXPECT_EQ(hour["blocked"], 1);
    EXPECT_EQ(hour["escalated"], 1);
    EXPECT_EQ(hour["clients"], 2);
}

TEST(Hub, ASlowViewerLosesSamplesButNeverAnAlarmAndIsToldOfTheGap) {
    Hub::Limits limits;
    limits.queue = 4;
    Hub hub({}, limits);
    auto s = hub.subscribe("127.0.0.1", "slow");
    (void)drain(*s);
    for (int i = 0; i < 6; ++i) {
        hub.system_sample({{"t", i}});
    }
    hub.request_started(start("a"));
    hub.request_read("a", Json::array({{{"action", "block"}}}), true, true);
    for (int i = 6; i < 12; ++i) {
        hub.system_sample({{"t", i}});
    }
    auto msgs = drain(*s);
    ASSERT_FALSE(msgs.empty());
    EXPECT_EQ(msgs[0].first, "gap");
    EXPECT_GT(msgs[0].second["dropped"].get<int>(), 0);
    std::vector<std::string> phases;
    for (const auto& [event, data] : msgs) {
        if (event == "request") {
            phases.push_back(data["phase"]);
        }
    }
    EXPECT_EQ(phases, (std::vector<std::string>{"started", "read"}));
}

TEST(Hub, TheSystemRingKeepsTheNewestSamples) {
    Hub::Limits limits;
    limits.samples = 900;
    Hub hub({}, limits);
    for (int i = 0; i < 905; ++i) {
        hub.system_sample({{"t", i}});
    }
    const Json all = hub.system()["samples"];
    ASSERT_EQ(all.size(), 900U);
    EXPECT_EQ(all.front()["t"], 5);
    EXPECT_EQ(hub.system(903)["samples"].size(), 1U);
}

TEST(Hub, ClientsListsViewersAndApiClientsByAddressAndAgentOnly) {
    auto now = std::chrono::system_clock::now();
    Hub hub({}, {}, [&] { return now; });
    hub.api_client("10.0.0.2", "openai-python/2");
    hub.api_client("10.0.0.2", "openai-python/2");
    auto viewer = hub.subscribe("10.0.0.3", "Firefox");
    Json c = hub.clients();
    ASSERT_EQ(c["api"].size(), 1U);
    EXPECT_EQ(c["api"][0]["requests"], 2);
    EXPECT_EQ(c["viewers"][0]["address"], "10.0.0.3");
    EXPECT_FALSE(c.dump().contains("prompt"));
    now += 61min;
    hub.api_client("10.0.0.4", "curl/8");
    EXPECT_EQ(hub.clients()["api"].size(), 1U);  // the first was last seen over an hour ago
    hub.unsubscribe(viewer);
    EXPECT_TRUE(hub.clients()["viewers"].empty());
}

TEST(Hub, PromptTextIsTheLastUserMessage) {
    EXPECT_EQ(
        sv::prompt_text(Json::array({{{"role", "system"}, {"content", "be nice"}},
                                     {{"role", "user"}, {"content", "first"}},
                                     {{"role", "assistant"}, {"content", "ok"}},
                                     {{"role", "user"},
                                      {"content", Json::array({{{"type", "text"}, {"text", "sec"}},
                                                               {{"type", "text"}, {"text", "ond"}}})}}})),
        "second");
    EXPECT_EQ(sv::prompt_text(Json::object()), "");
    EXPECT_EQ(sv::prompt_text(Json::array({{{"role", 1}, {"content", "x"}},
                                           {{"role", "user"}, {"content", Json::array({{{"type", 1}}})}}})),
              "");
}

// ---- the sampler's sources ----

class FakeRoots : public ::testing::Test {
  protected:
    void SetUp() override {
        root_ = fs::temp_directory_path() / ("tunvord-roots-" + std::to_string(::getpid()) + "-" +
                                             ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::remove_all(root_);
        roots_ = {root_ / "proc", root_ / "sys"};
    }
    void TearDown() override { fs::remove_all(root_); }
    void put(const fs::path& path, const std::string& text) {
        fs::create_directories(path.parent_path());
        std::ofstream(path) << text;
    }
    void process() {
        // Fields 10, 12, 14, 15, 20 and 23: minflt 500, majflt 7, utime 300, stime 100, 9 threads,
        // vsize 4096000. The name has a space and a parenthesis in it.
        put(roots_.proc / "self/stat",
            "42 (tun vord)) S 1 1 1 0 -1 0 500 0 7 0 300 100 0 0 20 0 9 0 100 4096000 50\n");
        put(roots_.proc / "self/status", "Name:\ttunvord\nVmRSS:\t   2048 kB\nCpus_allowed_list:\t0-3,6\n");
        put(roots_.proc / "self/limits",
            "Limit Soft Hard Units\nMax open files            1024  4096  files\n");
        put(roots_.proc / "self/fd/0", "");
        put(roots_.proc / "self/fd/1", "");
    }
    fs::path root_;
    sv::SystemRoots roots_;
};

TEST_F(FakeRoots, ProcessCountersAreRead) {
    process();
    const auto r = sv::read_process(roots_);
    EXPECT_DOUBLE_EQ(r.cpu_seconds.value_or(-1), 400.0 / static_cast<double>(sysconf(_SC_CLK_TCK)));
    EXPECT_EQ(r.minor_faults, 500U);
    EXPECT_EQ(r.major_faults, 7U);
    EXPECT_EQ(r.threads, 9U);
    EXPECT_EQ(r.vm_bytes, 4096000U);
    EXPECT_EQ(r.rss_bytes, 2048U * 1024);
    EXPECT_EQ(r.open_fds, 2U);
    EXPECT_EQ(r.max_fds, 1024U);
    EXPECT_EQ(sv::cpus_allowed(roots_), 5U);
}

TEST_F(FakeRoots, TheHottestCpuZoneCountsAndOtherZonesDont) {
    put(roots_.sys / "class/thermal/thermal_zone0/type", "acpitz\n");
    put(roots_.sys / "class/thermal/thermal_zone0/temp", "99000\n");
    put(roots_.sys / "class/thermal/thermal_zone1/type", "x86_pkg_temp\n");
    put(roots_.sys / "class/thermal/thermal_zone1/temp", "61500\n");
    put(roots_.sys / "class/thermal/thermal_zone2/type", "cpu-thermal\n");
    put(roots_.sys / "class/thermal/thermal_zone2/temp", "58000\n");
    put(roots_.sys / "devices/system/cpu/cpu0/thermal_throttle/package_throttle_count", "12\n");
    put(roots_.sys / "devices/system/cpu/cpu1/thermal_throttle/package_throttle_count", "12\n");
    const auto t = sv::read_thermal(roots_);
    EXPECT_EQ(t.celsius, 61.5);
    EXPECT_EQ(t.throttle_events, 12U);
    EXPECT_EQ(sv::find_sources(roots_).thermal_zone, "x86_pkg_temp");
}

TEST_F(FakeRoots, AMissingSourceLeavesItsMetricAbsentNotZero) {
    process();
    sv::SampleInput in;
    in.cpus = 4;
    in.before = sv::read_process(roots_);
    in.now = in.before;
    in.thermal_now = sv::read_thermal(roots_);  // no /sys at all
    const Json s = sv::make_sample(in);
    EXPECT_FALSE(s.contains("cpu_temperature_celsius"));
    EXPECT_FALSE(s.contains("cpu_throttled"));
    EXPECT_FALSE(s.contains("cpu_throttle_events_total"));
    EXPECT_EQ(s["resident_memory_bytes"], 2048U * 1024);
    EXPECT_EQ(s["cpu_utilisation"], 0.0);

    fs::remove_all(roots_.proc);
    in.now = sv::read_process(roots_);
    const Json empty = sv::make_sample(in);
    EXPECT_FALSE(empty.contains("resident_memory_bytes"));
    EXPECT_FALSE(empty.contains("cpu_utilisation"));
    EXPECT_FALSE(empty.contains("open_fds"));
}

TEST(Sample, RatesComeFromTwoReadingsOneIntervalApart) {
    sv::SampleInput in;
    in.cpus = 4;
    in.interval_s = 2;
    in.before.cpu_seconds = 10;
    in.now.cpu_seconds = 14;  // 4 CPU seconds in 2 s on 4 CPUs: half
    in.stats_before.generated_tokens_total = 100;
    in.stats_now.generated_tokens_total = 160;
    in.stats_before.prompt_tokens_total = 0;
    in.stats_now.prompt_tokens_total = 64;
    in.stats_now.kv_blocks_used = 3;
    in.kv_block_bytes = 1000;
    in.thermal_before.throttle_events = 5;
    in.thermal_now.throttle_events = 6;
    const Json s = sv::make_sample(in);
    EXPECT_DOUBLE_EQ(s["cpu_utilisation"].get<double>(), 0.5);
    EXPECT_DOUBLE_EQ(s["decode_tokens_per_s"].get<double>(), 30);
    EXPECT_DOUBLE_EQ(s["prefill_tokens_per_s"].get<double>(), 32);
    EXPECT_EQ(s["kv_bytes_used"], 3000);
    EXPECT_EQ(s["cpu_throttled"], true);
}

// ---- the listener ----

class Listener : public ::testing::Test {
  protected:
    void open(sv::ObserveOptions o = {}) {
        o.port = 0;
        listener_ = std::make_unique<sv::ObserveListener>(hub_, o, log_);
        auto port = listener_->start();
        ASSERT_TRUE(port) << port.error();
        port_ = *port;
    }
    [[nodiscard]] httplib::Client client() const {
        httplib::Client c("127.0.0.1", port_);
        c.set_read_timeout(5s);
        return c;
    }
    Hub hub_{[] {
        sv::EngineInfo i;
        i.version = "0.3.0";
        i.model = "tiny";
        return i;
    }()};
    sv::Logger log_{sv::LogLevel::error, sv::LogFormat::json, [](std::string_view) {}};
    std::unique_ptr<sv::ObserveListener> listener_;
    int port_ = 0;
};

TEST_F(Listener, ServesTheViewerAndTheStateOnLocalhost) {
    open();
    auto c = client();
    auto page = c.Get("/");
    ASSERT_TRUE(page);
    EXPECT_EQ(page->status, 200);
    EXPECT_TRUE(page->get_header_value("Content-Type").starts_with("text/html"));
    EXPECT_TRUE(page->get_header_value("Content-Security-Policy").contains("default-src 'self'"));
    auto state = c.Get("/v1/viewer/state");
    ASSERT_TRUE(state);
    EXPECT_EQ(state->status, 200);
    EXPECT_EQ(Json::parse(state->body)["schema"], "1.4");
    auto bad = c.Get("/v1/viewer/system?since=soon");
    ASSERT_TRUE(bad);
    EXPECT_EQ(bad->status, 400);
}

TEST_F(Listener, RejectsADnsNameThatIsntAllowed) {
    open();
    auto c = client();
    auto res = c.Get("/v1/viewer/state", httplib::Headers{{"Host", "evil.example:8081"}});
    ASSERT_TRUE(res);
    EXPECT_EQ(res->status, 421);
    auto phone = c.Get("/v1/viewer/state", httplib::Headers{{"Host", "192.168.1.20:8081"}});
    ASSERT_TRUE(phone);
    EXPECT_EQ(phone->status, 200);
}

TEST_F(Listener, WithATokenTheApiNeedsTheSessionCookie) {
    sv::ObserveOptions o;
    o.token = sv::observe_token();
    open(o);
    auto c = client();
    auto denied = c.Get("/v1/viewer/state");
    ASSERT_TRUE(denied);
    EXPECT_EQ(denied->status, 401);
    auto page = c.Get("/");  // the page itself loads, to read the token from its fragment
    ASSERT_TRUE(page);
    EXPECT_EQ(page->status, 200);
    auto wrong = c.Post("/v1/viewer/session", R"({"token":"nope"})", "application/json");
    ASSERT_TRUE(wrong);
    EXPECT_EQ(wrong->status, 401);
    auto ok = c.Post("/v1/viewer/session", Json{{"token", o.token}}.dump(), "application/json");
    ASSERT_TRUE(ok);
    ASSERT_EQ(ok->status, 200);
    const std::string cookie = ok->get_header_value("Set-Cookie");
    EXPECT_TRUE(cookie.contains("HttpOnly"));
    EXPECT_TRUE(cookie.contains("SameSite=Strict"));
    auto in = c.Get("/v1/viewer/state", httplib::Headers{{"Cookie", cookie.substr(0, cookie.find(';'))}});
    ASSERT_TRUE(in);
    EXPECT_EQ(in->status, 200);
    auto bearer = c.Get("/v1/viewer/state", httplib::Headers{{"Authorization", "Bearer " + o.token}});
    ASSERT_TRUE(bearer);
    EXPECT_EQ(bearer->status, 200);
}

TEST_F(Listener, TheEventStreamStartsWithHelloAndCarriesRequests) {
    open();
    std::string received;
    std::thread reader([&] {
        auto c = client();
        (void)c.Get("/v1/viewer/events", [&](const char* data, std::size_t n) {
            received.append(data, n);
            return !received.contains("event: request");
        });
    });
    for (int i = 0; i < 200 && hub_.clients()["viewers"].empty(); ++i) {
        std::this_thread::sleep_for(10ms);
    }
    hub_.request_started(start("a"));
    reader.join();
    EXPECT_TRUE(received.starts_with("event: hello\n"));
    EXPECT_TRUE(received.contains("\"phase\":\"started\""));
}

// Everything at once, as `tunvord serve` runs it: the engine, the sampler's thread, the observe
// listener and the API server, with a viewer reading while requests run. Under TSan this is the
// test that covers the threads the viewer API adds.
TEST(ViewerEndToEnd, AViewerSeesARealRequestAndSystemSamples) {
    tunvord::runtime::EngineOptions eo;
    eo.context = 128;
    auto engine = tunvord::runtime::Engine::open(std::string(TUNVORD_FIXTURES) + "/tiny-qwen3-q8_0.gguf", eo);
    ASSERT_TRUE(engine) << engine.error().message;
    sv::EngineInfo info;
    info.model = (*engine)->name();
    info.file_type = (*engine)->file_type();
    auto hub = std::make_shared<Hub>(info);
    sv::Logger log{sv::LogLevel::error, sv::LogFormat::json, [](std::string_view) {}};
    sv::SystemSampler sampler(*hub, **engine);
    sv::ObserveOptions oo;
    oo.port = 0;
    sv::ObserveListener listener(*hub, oo, log);
    auto observe_port = listener.start();
    ASSERT_TRUE(observe_port) << observe_port.error();
    sv::ServerOptions so;
    so.port = 0;
    sv::Server server(**engine, so, log, {}, hub);
    auto api_port = server.bind();
    ASSERT_TRUE(api_port) << api_port.error().message;
    std::thread serving([&] { (void)server.serve(); });

    std::string received;
    std::thread reader([&] {
        httplib::Client c("127.0.0.1", *observe_port);
        c.set_read_timeout(10s);
        (void)c.Get("/v1/viewer/events", [&](const char* data, std::size_t n) {
            received.append(data, n);
            return !(received.contains("\"phase\":\"finished\"") && received.contains("event: system"));
        });
    });
    for (int i = 0; i < 200 && hub->clients()["viewers"].empty(); ++i) {
        std::this_thread::sleep_for(10ms);
    }
    std::vector<std::thread> clients;
    clients.reserve(2);
    for (int k = 0; k < 2; ++k) {
        clients.emplace_back([&, k] {
            httplib::Client c("127.0.0.1", *api_port);
            c.set_read_timeout(20s);
            Json body = {{"messages", {{{"role", "user"}, {"content", "hello there"}}}},
                         {"max_tokens", 6},
                         {"stream", k == 1}};
            if (k == 0) {
                body["logprobs"] = true;
                body["top_logprobs"] = 2;
            }
            auto r = c.Post("/v1/chat/completions", {{"User-Agent", "test-client"}}, body.dump(),
                            "application/json");
            EXPECT_TRUE(r && r->status == 200);
            if (k == 0 && r) {
                // The engine finds more alternatives for the viewer; the client gets what it asked for.
                const Json lp = Json::parse(r->body)["choices"][0]["logprobs"]["content"];
                ASSERT_FALSE(lp.empty());
                EXPECT_EQ(lp[0]["top_logprobs"].size(), 2U);
            }
        });
    }
    for (auto& t : clients) {
        t.join();
    }
    reader.join();
    server.shutdown();
    serving.join();

    EXPECT_TRUE(received.starts_with("event: hello\n"));
    EXPECT_TRUE(received.contains("\"phase\":\"finished\""));
    EXPECT_TRUE(received.contains("event: system"));
    const Json requests = hub->requests()["requests"];
    ASSERT_EQ(requests.size(), 2U);
    EXPECT_EQ(requests[0]["prompt"], "hello there");
    EXPECT_EQ(hub->clients()["api"][0]["user_agent"], "test-client");
    const Json samples = hub->system()["samples"];
    ASSERT_FALSE(samples.empty());
    EXPECT_GT(samples.back()["generated_tokens_total"].get<std::uint64_t>(), 0U);

    // Each request's tokens: the prompt's pieces, the reply with its alternatives, and a norm
    // per layer for every position the model read.
    httplib::Client v("127.0.0.1", *observe_port);
    const std::string id = requests[0]["id"];
    auto t = v.Get("/v1/viewer/requests/" + id + "/tokens");
    ASSERT_TRUE(t);
    ASSERT_EQ(t->status, 200) << t->body;
    const Json tokens = Json::parse(t->body);
    EXPECT_TRUE(tokens["complete"].get<bool>());
    const auto prompt = tokens["prompt_tokens"].get<std::size_t>();
    const auto layers = tokens["layers"].get<std::size_t>();
    EXPECT_EQ(layers, (*engine)->config().layers);
    ASSERT_EQ(tokens["tokens"].size(), prompt + 6);
    EXPECT_EQ(tokens["tokens"][0]["segment"], "prompt");
    const Json& reply = tokens["tokens"][prompt];
    EXPECT_EQ(reply["segment"], "answer");
    EXPECT_EQ(reply["top"].size(), 5U);
    EXPECT_LE(reply["logprob"].get<double>(), 0);
    // The last reply token is never fed back, so the model read one position fewer.
    ASSERT_EQ(tokens["update_norm"].size(), prompt + 5);
    EXPECT_TRUE(tokens["update_norm"][0][0].is_null());
    EXPECT_GT(tokens["update_norm"][0][1].get<double>(), 0);
    EXPECT_EQ(tokens["residual_norm"][0].size(), layers);
    EXPECT_EQ(v.Get("/v1/viewer/requests/chatcmpl-none/tokens")->status, 404);
}

// A phone URL with a 64-character token: version 6 at level M (41 modules), plus the quiet zone.
TEST(Qr, ATokenUrlDrawsASquareCodeWithItsQuietZone) {
    const std::string code = sv::qr_terminal("http://192.168.1.20:8081/#token=" + std::string(64, 'a'));
    std::vector<std::string> lines;
    for (std::size_t at = 0; at < code.size();) {
        const auto end = code.find('\n', at);
        lines.push_back(code.substr(at, end - at));
        at = end + 1;
    }
    // Every cell is one 3-byte half or full block, or a space.
    auto cells = [](const std::string& line) {
        std::size_t n = 0;
        for (const char c : line) {
            n += (static_cast<unsigned char>(c) & 0xC0U) != 0x80U ? 1 : 0;
        }
        return n;
    };
    const std::size_t width = cells(lines.front());
    for (const auto& line : lines) {
        EXPECT_EQ(cells(line), width);
    }
    EXPECT_EQ(lines.size(), (width + 1) / 2);
    EXPECT_GE(width, 41U + 8U);
    // The quiet zone's first two rows are all light: full blocks.
    EXPECT_EQ(lines.front().find(' '), std::string::npos);
}

TEST(ListenerOptions, BeyondLocalhostWithoutATokenIsRefused) {
    Hub hub({});
    sv::Logger log{sv::LogLevel::error, sv::LogFormat::json, [](std::string_view) {}};
    sv::ObserveOptions o;
    o.host = "0.0.0.0";
    o.port = 0;
    sv::ObserveListener l(hub, o, log);
    EXPECT_FALSE(l.start());
}

}  // namespace
