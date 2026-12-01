#include "tunvord/cli/cli.hpp"

#include <pthread.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "tunvord/runtime/cpu.hpp"
#include "tunvord/runtime/engine.hpp"
#include "tunvord/runtime/memory.hpp"
#include "tunvord/server/server.hpp"
#include "tunvord/version.hpp"

namespace tunvord::cli {

namespace {

constexpr std::string_view kServeHelp = R"(Usage: tunvord serve --model FILE.gguf [options]

Serves the model over an OpenAI-compatible HTTP API.

  --model FILE             the GGUF file to serve (required)
  --alias NAME             the model's id in the API (default: the file's general.name)
  --host ADDR              listen address (default 127.0.0.1)
  --port N                 listen port (default 8080; 0 picks a free one)
  --api-key-file FILE      a bearer key, read from FILE (or TUNVORD_API_KEY); needed beyond localhost
  --insecure-no-auth       listen beyond localhost without a key
  --allowed-host NAME      a DNS name clients may use in Host, besides localhost and IP addresses;
                           repeatable (also TUNVORD_ALLOWED_HOSTS, comma-separated)
  --thinking on|off        whether thinking is on when a request doesn't say (default off)
  --reasoning-field NAME   reasoning_content (default) or reasoning
  --ctx-size N             positions per request, prompt plus reply (default 4096, or less
                           to fit the memory there is)
  --max-streams N          requests generating at once (default 4, or fewer to fit)
  --max-queue N            requests waiting to start; more get 429 (default 16)
  --kv-tokens N            positions in the KV cache (default max-streams x ctx-size)
  --kv-type f16|f32        KV cache precision (default f16)
  --threads N              compute threads (default: physical cores, capped by a cgroup CPU quota)
  --spin on|off            waiting compute threads spin briefly before sleeping
                           (default on, off under a CPU quota)
  --max-connections N      connection threads (default 32)
  --request-timeout S      seconds a request may take, queue included (default 600)
  --drain-timeout S        seconds running requests get to finish on SIGTERM (default 30)
  --log-format json|text   default: text on a terminal, JSON otherwise
  --log-level LEVEL        error, warn, info (default) or debug
)";

int usage_error(const std::string& message) {
    (void)std::fprintf(stderr, "tunvord: %s\nRun `tunvord serve --help` for the options.\n", message.c_str());
    return 2;
}

// Flags as --name value or --name=value; repeatable ones keep every value.
struct Flags {
    std::multimap<std::string, std::string> values;
    std::vector<std::string> switches;

    [[nodiscard]] std::optional<std::string> get(const std::string& name) const {
        const auto [first, last] = values.equal_range(name);
        if (first == last) {
            return std::nullopt;
        }
        return std::prev(last)->second;  // the last one given wins
    }
    [[nodiscard]] bool has(const std::string& name) const {
        return std::ranges::find(switches, name) != switches.end();
    }
};

std::optional<std::size_t> to_size(const std::string& s) {
    std::size_t used = 0;
    try {
        const unsigned long long v = std::stoull(s, &used);
        if (used == s.size() && s.find('-') == std::string::npos) {
            return static_cast<std::size_t>(v);
        }
    } catch (const std::exception&) {
        return std::nullopt;
    }
    return std::nullopt;
}

std::string trim(std::string_view s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    const auto e = s.find_last_not_of(" \t\r\n");
    return b == std::string_view::npos ? std::string() : std::string(s.substr(b, e - b + 1));
}

int serve(std::span<const std::string_view> args) {
    static const std::vector<std::string> kSwitches = {"--insecure-no-auth", "--help"};
    static const std::vector<std::string> kValued = {"--model",
                                                     "--alias",
                                                     "--host",
                                                     "--port",
                                                     "--api-key-file",
                                                     "--allowed-host",
                                                     "--thinking",
                                                     "--reasoning-field",
                                                     "--ctx-size",
                                                     "--max-streams",
                                                     "--max-queue",
                                                     "--kv-tokens",
                                                     "--kv-type",
                                                     "--max-connections",
                                                     "--request-timeout",
                                                     "--drain-timeout",
                                                     "--log-format",
                                                     "--log-level",
                                                     "--threads",
                                                     "--spin"};
    Flags flags;
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string arg(args[i]);
        std::string value;
        bool inline_value = false;
        if (const auto eq = arg.find('='); eq != std::string::npos) {
            value = arg.substr(eq + 1);
            arg = arg.substr(0, eq);
            inline_value = true;
        }
        if (std::ranges::find(kSwitches, arg) != kSwitches.end() && !inline_value) {
            flags.switches.push_back(arg);
        } else if (std::ranges::find(kValued, arg) != kValued.end()) {
            if (!inline_value) {
                if (i + 1 >= args.size()) {
                    return usage_error(arg + " needs a value");
                }
                value = std::string(args[++i]);
            }
            flags.values.emplace(arg, value);
        } else {
            return usage_error("unknown option " + arg);
        }
    }
    if (flags.has("--help")) {
        (void)std::fwrite(kServeHelp.data(), 1, kServeHelp.size(), stdout);
        return 0;
    }

    const auto model_path = flags.get("--model");
    if (!model_path) {
        return usage_error("--model is required");
    }
    runtime::EngineOptions eo;
    server::ServerOptions so;
    auto size_flag = [&](const std::string& name, std::size_t& out) -> bool {
        if (auto v = flags.get(name)) {
            auto n = to_size(*v);
            if (!n) {
                return false;
            }
            out = *n;
        }
        return true;
    };
    std::size_t port = 8080;
    const runtime::ThreadDefault detected = runtime::default_threads();
    eo.threads = detected.threads;
    eo.spin = !detected.quota;
    std::string threads_source = detected.source;
    std::size_t request_timeout = 600;
    std::size_t drain_timeout = 30;
    for (auto [name, out] : std::initializer_list<std::pair<const char*, std::size_t*>>{
             {"--ctx-size", &eo.context},
             {"--max-streams", &eo.max_streams},
             {"--max-queue", &eo.max_queue},
             {"--kv-tokens", &eo.kv_tokens},
             {"--max-connections", &so.max_connections},
             {"--port", &port},
             {"--request-timeout", &request_timeout},
             {"--drain-timeout", &drain_timeout},
             {"--threads", &eo.threads}}) {
        if (!size_flag(name, *out)) {
            return usage_error(std::string(name) + " must be a whole number");
        }
    }
    if (eo.context < 2 || eo.max_streams == 0) {
        return usage_error("--ctx-size must be at least 2 and --max-streams at least 1");
    }
    if (flags.get("--threads")) {
        if (eo.threads == 0) {
            return usage_error("--threads must be at least 1");
        }
        threads_source = "--threads";
    }
    if (auto v = flags.get("--spin")) {
        if (*v != "on" && *v != "off") {
            return usage_error("--spin must be on or off");
        }
        eo.spin = *v == "on";
    }
    if (port > 65535) {
        return usage_error("--port must be at most 65535");
    }
    so.port = static_cast<int>(port);
    eo.request_timeout = std::chrono::seconds(request_timeout);
    so.drain_timeout = std::chrono::seconds(drain_timeout);
    if (auto v = flags.get("--kv-type")) {
        if (*v != "f16" && *v != "f32") {
            return usage_error("--kv-type must be f16 or f32");
        }
        eo.kv_type = *v == "f32" ? model::KvType::f32 : model::KvType::f16;
    }
    so.host = flags.get("--host").value_or("127.0.0.1");
    so.model_alias = flags.get("--alias").value_or("");
    so.insecure_no_auth = flags.has("--insecure-no-auth");
    if (auto v = flags.get("--thinking")) {
        if (*v != "on" && *v != "off") {
            return usage_error("--thinking must be on or off");
        }
        so.default_thinking = *v == "on";
    }
    if (auto v = flags.get("--reasoning-field")) {
        if (*v != "reasoning_content" && *v != "reasoning") {
            return usage_error("--reasoning-field must be reasoning_content or reasoning");
        }
        so.reasoning_field =
            *v == "reasoning" ? server::ReasoningField::reasoning : server::ReasoningField::reasoning_content;
    }
    const auto [hosts_first, hosts_last] = flags.values.equal_range("--allowed-host");
    for (auto it = hosts_first; it != hosts_last; ++it) {
        so.allowed_hosts.push_back(it->second);
    }
    if (const char* env = std::getenv("TUNVORD_ALLOWED_HOSTS")) {
        std::string list(env);
        for (std::size_t start = 0; start <= list.size();) {
            const auto comma = std::min(list.find(',', start), list.size());
            if (auto name = trim(list.substr(start, comma - start)); !name.empty()) {
                so.allowed_hosts.push_back(name);
            }
            start = comma + 1;
        }
    }
    // The key comes from a file or the environment, never the command line, where any local
    // user could read it in the process list.
    if (auto file = flags.get("--api-key-file")) {
        std::ifstream in(*file);
        if (!in) {
            return usage_error("can't read " + *file);
        }
        std::string key((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        so.api_key = trim(key);
        if (so.api_key.empty()) {
            return usage_error(*file + " is empty");
        }
    } else if (const char* env = std::getenv("TUNVORD_API_KEY"); env != nullptr && *env != '\0') {
        so.api_key = trim(env);
    }

    server::LogFormat format = isatty(STDERR_FILENO) != 0 ? server::LogFormat::text : server::LogFormat::json;
    if (auto v = flags.get("--log-format")) {
        if (*v != "json" && *v != "text") {
            return usage_error("--log-format must be json or text");
        }
        format = *v == "json" ? server::LogFormat::json : server::LogFormat::text;
    }
    server::LogLevel level = server::LogLevel::info;
    if (auto v = flags.get("--log-level")) {
        const std::map<std::string, server::LogLevel> levels = {{"error", server::LogLevel::error},
                                                                {"warn", server::LogLevel::warn},
                                                                {"info", server::LogLevel::info},
                                                                {"debug", server::LogLevel::debug}};
        const auto it = levels.find(*v);
        if (it == levels.end()) {
            return usage_error("--log-level must be error, warn, info or debug");
        }
        level = it->second;
    }
    server::Logger log(level, format);

    // SIGINT and SIGTERM are blocked in every thread and taken by one waiting thread, which runs
    // the drain. Blocking them before any thread starts makes every later thread inherit the mask.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);

    // Fit the KV cache and streams into the memory there is, or refuse with the numbers.
    runtime::MemoryAsk ask;
    if (flags.get("--ctx-size")) {
        ask.context = eo.context;
    }
    if (flags.get("--max-streams")) {
        ask.streams = eo.max_streams;
    }
    if (flags.get("--kv-tokens")) {
        ask.kv_tokens = eo.kv_tokens;
    }
    auto needs = runtime::model_needs(*model_path, eo.kv_type == model::KvType::f32 ? 4 : 2);
    if (!needs) {
        log.log(server::LogLevel::error, "model.load_failed", {{"error", needs.error().message}});
        return 1;
    }
    const auto limit = runtime::memory_limit();
    auto plan = runtime::plan_memory(*needs, ask, limit);
    if (!plan) {
        log.log(server::LogLevel::error, "memory.too_small", {{"error", plan.error().message}});
        return 1;
    }
    eo.context = plan->context;
    eo.max_streams = plan->streams;
    eo.kv_tokens = plan->kv_tokens;
    log.log(limit ? server::LogLevel::info : server::LogLevel::warn, "memory.plan",
            {{"context", plan->context},
             {"streams", plan->streams},
             {"kv_tokens", plan->kv_tokens},
             {"kv_mib", plan->kv_bytes >> 20U},
             {"limit_mib", limit ? limit->bytes >> 20U : 0},
             {"limit_from", limit ? limit->source : "none"},
             {"why", plan->reason}});

    const auto load_start = std::chrono::steady_clock::now();
    auto engine = runtime::Engine::open(*model_path, eo);
    if (!engine) {
        log.log(server::LogLevel::error, "model.load_failed", {{"error", engine.error().message}});
        return 1;
    }
    const auto& c = (*engine)->config();
    const std::size_t kv_tokens = eo.kv_tokens != 0 ? eo.kv_tokens : eo.max_streams * eo.context;
    log.log(
        server::LogLevel::info, "model.loaded",
        {{"model", (*engine)->name()},
         {"layers", c.layers},
         {"hidden", c.hidden},
         {"vocab", c.vocab},
         {"chat_template", (*engine)->chat_template() != nullptr},
         {"kv_tokens", kv_tokens},
         {"kv_mib",
          ((kv_tokens + model::kBlockTokens - 1) / model::kBlockTokens) * (*engine)->kv_block_bytes() >> 20U},
         {"ms",
          std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - load_start)
              .count()}});

    server::Server server(**engine, so, log);
    auto port_bound = server.bind();
    if (!port_bound) {
        log.log(server::LogLevel::error, "listen_failed", {{"error", port_bound.error().message}});
        return 1;
    }
    log.log(server::LogLevel::info, "listening",
            {{"host", so.host},
             {"port", *port_bound},
             {"auth", !so.api_key.empty()},
             {"thinking_default", so.default_thinking},
             {"max_streams", eo.max_streams},
             {"context", eo.context},
             {"threads", eo.threads},
             {"threads_from", threads_source},
             {"spin", eo.spin}});

    std::thread waiter([&] {
        int sig = 0;
        if (sigwait(&signals, &sig) == 0) {
            log.log(server::LogLevel::info, "signal", {{"signal", sig == SIGTERM ? "SIGTERM" : "SIGINT"}});
        }
        server.shutdown();
    });
    const bool ok = server.serve();
    // The listener stopped: either the waiter drained it, or it failed. Wake the waiter if it is
    // still waiting, so it can return; the signal is blocked everywhere, so only sigwait sees it.
    (void)kill(getpid(), SIGTERM);
    waiter.join();
    return ok ? 0 : 1;
}

}  // namespace

int run(std::span<const std::string_view> args) {
    if (args.size() == 1 && args[0] == "--version") {
        const int written = std::printf("tunvord %.*s\n", static_cast<int>(version.size()), version.data());
        return written < 0 ? 1 : 0;
    }
    if (!args.empty() && args[0] == "serve") {
        return serve(args.subspan(1));
    }
    (void)std::fputs("Usage: tunvord serve --model FILE.gguf [options]\n       tunvord --version\n", stderr);
    return 2;
}

}  // namespace tunvord::cli
