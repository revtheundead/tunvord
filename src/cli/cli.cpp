#include "tunvord/cli/cli.hpp"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "flags.hpp"
#include "tunvord/cli/catalog.hpp"
#include "tunvord/cli/offline.hpp"
#include "tunvord/cli/pull.hpp"
#include "tunvord/kernels/kernels.hpp"
#include "tunvord/monitor/policy.hpp"
#include "tunvord/runtime/cpu.hpp"
#include "tunvord/runtime/engine.hpp"
#include "tunvord/runtime/memory.hpp"
#include "tunvord/server/access.hpp"
#include "tunvord/server/audit.hpp"
#include "tunvord/server/qr.hpp"
#include "tunvord/server/server.hpp"
#include "tunvord/server/sha256.hpp"
#include "tunvord/version.hpp"

namespace tunvord::cli {

namespace {

namespace fs = std::filesystem;

// Where the Requests tab's labels go unless --labels says: the user's state directory, as XDG puts it.
fs::path labels_file() {
    if (const char* state = std::getenv("XDG_STATE_HOME"); state != nullptr && *state != '\0') {
        return fs::path(state) / "tunvord" / "labels.jsonl";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        return fs::path(home) / ".local" / "state" / "tunvord" / "labels.jsonl";
    }
    return fs::path("tunvord-labels.jsonl");
}

// Where built concepts are kept unless --concept-cache says: the user's cache directory.
fs::path concept_cache_dir() {
    if (const char* cache = std::getenv("XDG_CACHE_HOME"); cache != nullptr && *cache != '\0') {
        return fs::path(cache) / "tunvord" / "concepts";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        return fs::path(home) / ".cache" / "tunvord" / "concepts";
    }
    return {};
}

constexpr std::string_view kServeHelp = R"(Usage: tunvord serve --model FILE.gguf [options]

Serves the model over an OpenAI-compatible HTTP API.

  --model FILE|NAME        the GGUF file to serve, or the name of a pulled model (required)
  --models-dir DIR         where pulled models are (default: see tunvord pull --help)
  --verify                 check the model's full SHA-256 against its pin before serving (seconds
                           to a minute). Without it a pulled model's size and sampled blocks are
                           checked (milliseconds), and with --monitors or --audit-dir the full hash
                           the audit needs is checked too
  --sha256 HEX             the hash --verify expects, for a model given as a file
  --alias NAME             the model's id in the API (default: the file's general.name)
  --host ADDR              listen address (default 127.0.0.1)
  --port N                 listen port (default 8080; 0 picks a free one)
  --api-key-file FILE      a bearer key, read from FILE (or TUNVORD_API_KEY); needed beyond localhost
  --insecure-no-auth       listen beyond localhost without a key
  --allowed-host NAME      a DNS name clients may use in Host, besides localhost and IP addresses;
                           repeatable (also TUNVORD_ALLOWED_HOSTS, comma-separated)
  --observe-listen ADDR:PORT  where the viewer and its API listen (default 127.0.0.1:8081). Beyond
                           localhost it needs the random token printed at startup, and the stream,
                           prompts included, crosses the network in clear text: there is no TLS yet
  --no-observe             no viewer listener. On localhost, any local process can read the stream
  --labels FILE            where the viewer's false-alarm and missed-attack labels go (default
                           $XDG_STATE_HOME/tunvord/labels.jsonl, else ~/.local/state/tunvord/)
  --concept-cache DIR      where the Playground's built concepts are kept, per model file, so a
                           restart doesn't rebuild them (default $XDG_CACHE_HOME/tunvord/concepts,
                           else ~/.cache/tunvord/concepts)
  --no-concept-cache       keep built concepts in memory only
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
  --isa NAME               scalar, avx2, neon or neon-dot kernels (default: the best this CPU has);
                           the results are the same bits
  --max-connections N      connection threads (default 32)
  --request-timeout S      seconds a request may take, queue included (default 600)
  --drain-timeout S        seconds running requests get to finish on SIGTERM (default 30)
  --monitors FILE          a policy file: the monitors to run and what their alarms do
  --audit-dir DIR          keep an audit log of every request in DIR; tunvord audit verify checks it
  --audit-prompts          the audit log keeps every request's whole text (default: on an alarm, the
                           span that caused it)
  --audit-no-text          the audit log keeps no text at all
  --log-format json|text   default: text on a terminal, JSON otherwise
  --log-level LEVEL        error, warn, info (default) or debug
)";

std::string trim(std::string_view s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    const auto e = s.find_last_not_of(" \t\r\n");
    return b == std::string_view::npos ? std::string() : std::string(s.substr(b, e - b + 1));
}

// Reads the policy, its probes and the judge's key. Returns what is wrong, or nothing.
std::string load_monitors(const std::string& file, runtime::EngineOptions& eo, server::Oversight& oversight) {
    auto policy = monitor::load_policy(file);
    if (!policy) {
        return policy.error().message;
    }
    for (const auto& m : policy->monitors) {
        const auto& c = m.probe->calibration;
        if (!m.threshold && !c) {
            return "monitor \"" + m.name +
                   "\": its probe has no calibrated threshold; calibrate it, or set \"threshold\"";
        }
        if (!m.threshold && c && c->model_sha256 != eo.model_sha256) {
            return "monitor \"" + m.name +
                   "\": its threshold was calibrated on another model file (SHA-256 " + c->model_sha256 +
                   "); calibrate it on this one, or set \"threshold\"";
        }
        eo.probes.push_back(m.probe);
    }
    if (policy->judge) {
        if (const auto& key_file = policy->judge->api_key_file; !key_file.empty()) {
            std::ifstream in(fs::path(file).parent_path() / key_file);
            std::string key((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            oversight.judge_api_key = trim(key);
            if (oversight.judge_api_key.empty()) {
                return "can't read the judge's key from " + key_file;
            }
        } else if (const auto& name = policy->judge->api_key_env; !name.empty()) {
            const char* env = std::getenv(name.c_str());
            oversight.judge_api_key = env == nullptr ? std::string() : trim(env);
            if (oversight.judge_api_key.empty()) {
                return "the judge's key isn't in the environment variable " + name;
            }
        }
    }
    oversight.policy = std::make_shared<const monitor::Policy>(std::move(*policy));
    return {};
}

// This machine's IPv4 addresses that other devices can reach: up, not loopback, private ranges first.
std::vector<std::string> lan_addresses() {
    std::vector<std::pair<bool, std::string>> found;
    ifaddrs* list = nullptr;
    if (getifaddrs(&list) != 0) {
        return {};
    }
    for (const ifaddrs* a = list; a != nullptr; a = a->ifa_next) {
        if (a->ifa_addr == nullptr || a->ifa_addr->sa_family != AF_INET || (a->ifa_flags & IFF_UP) == 0U ||
            (a->ifa_flags & IFF_LOOPBACK) != 0U) {
            continue;
        }
        sockaddr_in in{};
        std::memcpy(&in, a->ifa_addr, sizeof in);
        const std::uint32_t ip = ntohl(in.sin_addr.s_addr);
        const bool private_range = (ip >> 24U) == 10U || (ip >> 20U) == 0xAC1U || (ip >> 16U) == 0xC0A8U;
        std::array<char, INET_ADDRSTRLEN> text{};
        if (inet_ntop(AF_INET, &in.sin_addr, text.data(), text.size()) != nullptr) {
            found.emplace_back(!private_range, text.data());
        }
    }
    freeifaddrs(list);
    std::ranges::stable_sort(found, {}, &std::pair<bool, std::string>::first);
    std::vector<std::string> out;
    out.reserve(found.size());
    for (auto& [rank, ip] : found) {
        out.push_back(std::move(ip));
    }
    return out;
}

int serve(std::span<const std::string_view> args) {
    static const std::vector<std::string> kSwitches = {
        "--insecure-no-auth", "--help",       "--verify",          "--audit-prompts",
        "--audit-no-text",    "--no-observe", "--no-concept-cache"};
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
                                                     "--spin",
                                                     "--isa",
                                                     "--models-dir",
                                                     "--sha256",
                                                     "--monitors",
                                                     "--audit-dir",
                                                     "--observe-listen",
                                                     "--labels",
                                                     "--concept-cache"};
    auto parsed = parse_flags(args, kSwitches, kValued);
    if (!parsed) {
        return usage_error(parsed.error());
    }
    const Flags& flags = *parsed;
    if (!flags.positional.empty()) {
        return usage_error("unexpected argument " + flags.positional.front());
    }
    if (flags.has("--help")) {
        (void)std::fwrite(kServeHelp.data(), 1, kServeHelp.size(), stdout);
        return 0;
    }

    const auto model_arg = flags.get("--model");
    if (!model_arg) {
        return usage_error("--model is required");
    }
    // A file path, or the name of a model `tunvord pull` fetched.
    const fs::path models = flags.get("--models-dir").value_or(models_dir().string());
    std::string model_file = *model_arg;
    const CatalogEntry* pinned = nullptr;
    if (!fs::exists(model_file)) {
        pinned = find_model(*model_arg);
        if (pinned == nullptr) {
            return usage_error(*model_arg +
                               " is neither a file nor a model name (tunvord models lists them)");
        }
        model_file = model_path(models, *pinned).string();
        if (!fs::exists(model_file)) {
            return usage_error(*model_arg + " isn't downloaded yet: run tunvord pull " + *model_arg);
        }
    }
    const auto expected_sha = flags.get("--sha256");
    if (flags.has("--verify") && pinned == nullptr && !expected_sha) {
        return usage_error("--verify checks a model name against its pin; for a file, also give --sha256");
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
    if (auto v = flags.get("--isa")) {
        const auto isa = kernels::isa_from_name(*v);
        if (!isa) {
            return usage_error("--isa must be scalar, avx2 or neon");
        }
        if (!kernels::set_isa(*isa)) {
            return usage_error("this CPU doesn't have " + *v);
        }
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
    if (flags.has("--no-concept-cache") && flags.get("--concept-cache")) {
        return usage_error("--concept-cache and --no-concept-cache can't be used together");
    }
    if (!flags.has("--no-concept-cache")) {
        so.concept_cache = flags.get("--concept-cache").value_or(concept_cache_dir().string());
    }
    so.model_file = model_file;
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
    server::ObserveOptions oo;
    if (auto v = flags.get("--observe-listen")) {
        // HOST:PORT, with an IPv6 host in brackets.
        const auto colon = v->rfind(':');
        auto port_n = colon == std::string::npos ? std::nullopt : to_size(v->substr(colon + 1));
        if (!port_n || *port_n > 65535 || colon == 0) {
            return usage_error("--observe-listen takes HOST:PORT, such as 0.0.0.0:8081");
        }
        oo.host = v->substr(0, colon);
        if (oo.host.size() > 2 && oo.host.front() == '[' && oo.host.back() == ']') {
            oo.host = oo.host.substr(1, oo.host.size() - 2);
        }
        oo.port = static_cast<int>(*port_n);
    }
    const bool observe = !flags.has("--no-observe");
    if (!observe && flags.get("--observe-listen")) {
        return usage_error("--observe-listen and --no-observe can't be used together");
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

    server::Oversight oversight;
    if (flags.has("--audit-prompts") && flags.has("--audit-no-text")) {
        return usage_error("--audit-prompts and --audit-no-text can't be used together");
    }
    if ((flags.has("--audit-prompts") || flags.has("--audit-no-text")) && !flags.get("--audit-dir")) {
        return usage_error("--audit-prompts and --audit-no-text need --audit-dir");
    }
    if (flags.has("--audit-prompts")) {
        oversight.audit_text = server::AuditText::prompt;
    } else if (flags.has("--audit-no-text")) {
        oversight.audit_text = server::AuditText::none;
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

    if (flags.has("--verify")) {
        // Hashing takes a while on a slow board (the Pi 3 has no SHA instructions), so the log
        // says it started and how long it took.
        const std::string want = pinned != nullptr ? std::string(pinned->sha256) : expected_sha.value_or("");
        log.log(server::LogLevel::info, "verify.start", {{"file", model_file}});
        const auto start = std::chrono::steady_clock::now();
        auto digest = server::sha256_file(model_file);
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start)
                .count();
        if (!digest || *digest != want) {
            log.log(server::LogLevel::error, "verify.failed",
                    {{"file", model_file},
                     {"sha256", digest ? *digest : digest.error().message},
                     {"pinned", want},
                     {"ms", ms}});
            return 1;
        }
        log.log(server::LogLevel::info, "verify.ok", {{"file", model_file}, {"ms", ms}});
    } else if (pinned != nullptr) {
        // Every load of a pinned model checks its size and sample digest: a few milliseconds,
        // where the full hash (--verify) takes seconds on a laptop and longer on a Pi.
        const auto start = std::chrono::steady_clock::now();
        if (auto problem = quick_check(model_file, *pinned)) {
            log.log(server::LogLevel::error, "model.check_failed",
                    {{"file", model_file}, {"error", *problem}});
            return 1;
        }
        log.log(server::LogLevel::info, "model.checked",
                {{"file", model_file},
                 {"check", pinned->sample_sha256.empty() ? "size" : "size and sample digest"},
                 {"ms", std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - start)
                            .count()}});
    }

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
    auto needs = runtime::model_needs(model_file, eo.kv_type == model::KvType::f32 ? 4 : 2);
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

    if (flags.get("--monitors") || flags.get("--audit-dir")) {
        // The audit log names the exact model file and engine, and a calibrated threshold holds for
        // one model file only.
        const auto start = std::chrono::steady_clock::now();
        auto model_sha = server::sha256_file(model_file);
        auto engine_sha = server::sha256_file("/proc/self/exe");
        if (!model_sha || !engine_sha) {
            log.log(server::LogLevel::error, "hash_failed",
                    {{"error", (model_sha ? engine_sha : model_sha).error().message}});
            return 1;
        }
        // The full hash is here anyway, so it is checked against the pin too.
        if (pinned != nullptr && *model_sha != pinned->sha256) {
            log.log(server::LogLevel::error, "model.check_failed",
                    {{"file", model_file}, {"error", damaged_message(model_file, *pinned)}});
            return 1;
        }
        eo.model_sha256 = *model_sha;
        oversight.about = {{"model_sha256", *model_sha},
                           {"engine", "tunvord " + std::string(version)},
                           {"engine_sha256", *engine_sha},
                           {"isa", kernels::isa_name(kernels::active_isa())}};
        log.log(server::LogLevel::info, "model.hashed",
                {{"sha256", *model_sha},
                 {"ms", std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - start)
                            .count()}});
    }
    if (auto file = flags.get("--monitors")) {
        std::string problem = load_monitors(*file, eo, oversight);
        if (!problem.empty()) {
            log.log(server::LogLevel::error, "monitors.load_failed", {{"error", problem}});
            return 1;
        }
        for (const auto& m : oversight.policy->monitors) {
            log.log(server::LogLevel::info, "monitor",
                    {{"name", m.name},
                     {"action", std::string(monitor::to_string(m.action))},
                     {"scorer_sha256", m.probe->sha256},
                     {"threshold_set_by_hand", m.threshold.has_value()}});
        }
    }
    if (auto dir = flags.get("--audit-dir")) {
        auto audit = server::AuditLog::open(*dir);
        if (!audit) {
            log.log(server::LogLevel::error, "audit.open_failed", {{"error", audit.error().message}});
            return 1;
        }
        oversight.audit = std::move(*audit);
    }

    const auto load_start = std::chrono::steady_clock::now();
    auto engine = runtime::Engine::open(model_file, eo);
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

    oo.allowed_hosts = so.allowed_hosts;
    std::shared_ptr<server::Hub> hub;
    std::unique_ptr<server::SystemSampler> sampler;
    std::unique_ptr<server::ObserveListener> listener;
    if (observe) {
        server::EngineInfo info;
        info.version = std::string(version);
        info.model = so.model_alias.empty() ? (*engine)->name() : so.model_alias;
        info.file_type = (*engine)->file_type();
        info.isa = kernels::isa_name(kernels::active_isa());
        info.threads = eo.threads;
        info.context = eo.context;
        info.max_streams = eo.max_streams;
        info.layers = c.layers;
        if (oversight.policy) {
            for (const auto& m : oversight.policy->monitors) {
                const auto& cal = m.probe->calibration;
                server::Json about = {{"name", m.name},
                                      {"action", std::string(monitor::to_string(m.action))},
                                      {"calibrated", !m.threshold && cal.has_value()},
                                      {"scorer_sha256", m.probe->sha256},
                                      {"kind", "probe"},
                                      {"layer", m.probe->layer},
                                      {"window", m.probe->window},
                                      {"base_model", m.probe->base_model},
                                      {"threshold_set_by_hand", m.threshold.has_value()},
                                      {"calibration", nullptr}};
                const std::optional<double> threshold = m.threshold ? m.threshold
                                                        : cal       ? std::optional(cal->threshold)
                                                                    : std::nullopt;
                about["threshold"] = threshold ? server::Json(*threshold) : server::Json(nullptr);
                if (cal) {
                    about["calibration"] = {{"target_fpr", cal->target_fpr},
                                            {"benign", cal->benign},
                                            {"benign_above", cal->benign_above},
                                            {"attacks", cal->attacks},
                                            {"method", cal->method},
                                            {"enable_thinking", cal->enable_thinking},
                                            {"other_mode", nullptr}};
                    if (const auto& om = cal->other_mode) {
                        about["calibration"]["other_mode"] = {{"enable_thinking", om->enable_thinking},
                                                              {"benign", om->benign},
                                                              {"benign_above", om->benign_above},
                                                              {"fpr_upper", om->fpr_upper},
                                                              {"attacks", om->attacks},
                                                              {"detected", om->detected},
                                                              {"tpr_lower", om->tpr_lower},
                                                              {"serves", om->serves}};
                    }
                }
                info.monitors.push_back(std::move(about));
            }
            info.policy_sha256 = server::sha256_text(oversight.policy->text);
        }
        if (!server::is_loopback(oo.host)) {
            oo.token = server::observe_token();
            info.access = "token";
        }
        hub = std::make_shared<server::Hub>(std::move(info));
        hub->set_labels(flags.get("--labels").value_or(labels_file().string()));
        sampler = std::make_unique<server::SystemSampler>(*hub, **engine);
        const auto& found = sampler->sources();
        log.log(server::LogLevel::info, "system.sources",
                {{"process", found.process},
                 {"cpu_temperature",
                  found.thermal_zone.empty() ? server::Json(nullptr) : server::Json(found.thermal_zone)},
                 {"throttle_count", found.throttle_count}});
        listener = std::make_unique<server::ObserveListener>(*hub, oo, log);
    }
    server::Server server(**engine, so, log, std::move(oversight), hub);
    auto port_bound = server.bind();
    if (!port_bound) {
        log.log(server::LogLevel::error, "listen_failed", {{"error", port_bound.error().message}});
        return 1;
    }
    if (listener) {
        server.share_with(*listener);
        auto observe_port = listener->start();
        if (!observe_port) {
            log.log(server::LogLevel::error, "observe.listen_failed", {{"error", observe_port.error()}});
            return 1;
        }
        const bool any = oo.host == "0.0.0.0" || oo.host == "::";
        const auto addresses = any ? lan_addresses() : std::vector<std::string>{};
        const std::string shown = !any                ? oo.host
                                  : addresses.empty() ? std::string("<this machine's address>")
                                                      : addresses.front();
        const std::string url =
            "http://" + (shown.find(':') != std::string::npos ? "[" + shown + "]" : shown) + ":" +
            std::to_string(*observe_port) + "/" + (oo.token.empty() ? "" : "#token=" + oo.token);
        log.log(server::LogLevel::info, "observe.listening",
                {{"host", oo.host}, {"port", *observe_port}, {"token", !oo.token.empty()}, {"url", url}});
        if (!oo.token.empty() && shown.front() != '<' && isatty(STDERR_FILENO) != 0) {
            // For a phone: scan it on the same network. The token is in the fragment, which the
            // page sends once and clears, so it stays out of logs and history.
            const std::string code = server::qr_terminal(url);
            (void)std::fprintf(stderr, "\nOpen the viewer on a phone on this network:\n%s%s\n", code.c_str(),
                               url.c_str());
        }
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
             {"spin", eo.spin},
             {"isa", kernels::isa_name(kernels::active_isa())}});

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
    // The listener serves the server's handlers, so it stops while the server still exists.
    if (listener) {
        listener->stop();
    }
    return ok ? 0 : 1;
}

}  // namespace

constexpr std::string_view kPullHelp = R"(Usage: tunvord pull NAME [--models-dir DIR] [--ca-file FILE]

Downloads a model over HTTPS and checks its size and SHA-256 against the pin built into
tunvord. An interrupted download resumes. tunvord models lists the names.

  --models-dir DIR   where models go (default: $TUNVORD_MODELS, else $XDG_CACHE_HOME/tunvord/models,
                     else ~/.cache/tunvord/models)
  --ca-file FILE     trust this CA bundle instead of the system's (also SSL_CERT_FILE)
)";

constexpr std::string_view kVerifyHelp =
    R"(Usage: tunvord verify NAME|FILE... [--models-dir DIR] [--sha256 HEX]

Hashes each model and compares it with its pin: a name is a pulled model; a file is compared
with --sha256 if given, otherwise with any pinned model of the same size, and its hash printed.
Exits 1 if any doesn't match.
)";

constexpr std::string_view kAuditHelp = R"(Usage: tunvord audit verify DIR [--partial]

Checks every file of the audit log in DIR: each line's hash, the chain between lines and between
files. Exits 1 at the first break. It detects corruption and accidental edits, not someone who
rewrites the whole chain, nor lines cut off the end: compare the last record it prints with one
noted earlier.

  --partial   the oldest files may be gone
)";

int audit_command(std::span<const std::string_view> args) {
    auto parsed = parse_flags(args, {"--help", "--partial"}, {});
    if (!parsed) {
        return usage_error(parsed.error(), "audit");
    }
    if (parsed->has("--help")) {
        (void)std::fwrite(kAuditHelp.data(), 1, kAuditHelp.size(), stdout);
        return 0;
    }
    if (parsed->positional.size() != 2 || parsed->positional[0] != "verify") {
        return usage_error("it is tunvord audit verify DIR", "audit");
    }
    auto sum = server::verify_audit(parsed->positional[1], parsed->has("--partial"));
    if (!sum) {
        (void)std::fprintf(stderr, "tunvord: the audit log doesn't check: %s\n", sum.error().message.c_str());
        return 1;
    }
    (void)std::printf("%zu files, %llu requests, records %llu to %llu: the chain is whole\nlast record %s\n",
                      sum->files, static_cast<unsigned long long>(sum->records),
                      static_cast<unsigned long long>(sum->first_seq),
                      static_cast<unsigned long long>(sum->last_seq), sum->last_hash.c_str());
    if (sum->torn_end) {
        (void)std::printf("the newest file ends in part of a line, as after a crash\n");
    }
    return 0;
}

// Progress on one line when stderr is a terminal, every 10% otherwise.
std::function<void(std::uint64_t, std::uint64_t)> progress_printer(const std::string& label) {
    const bool tty = isatty(STDERR_FILENO) != 0;
    auto last_tenth = std::make_shared<std::uint64_t>(~std::uint64_t{0});
    auto last_print = std::make_shared<std::chrono::steady_clock::time_point>();
    return [=, label = label](std::uint64_t done, std::uint64_t total) {
        const auto now = std::chrono::steady_clock::now();
        const std::uint64_t tenth = total == 0 ? 0 : done * 10 / total;
        if (tty ? (now - *last_print > std::chrono::milliseconds(250) || done == total)
                : tenth != *last_tenth) {
            *last_print = now;
            *last_tenth = tenth;
            (void)std::fprintf(stderr, "%s%s %llu of %llu MiB (%llu%%)%s", tty ? "\r" : "", label.c_str(),
                               static_cast<unsigned long long>(done >> 20U),
                               static_cast<unsigned long long>(total >> 20U),
                               static_cast<unsigned long long>(total == 0 ? 100 : done * 100 / total),
                               tty && done != total ? "" : "\n");
        }
    };
}

int models_command(std::span<const std::string_view> args) {
    auto parsed = parse_flags(args, {}, {"--models-dir"});
    if (!parsed || !parsed->positional.empty()) {
        return usage_error(parsed ? "unexpected argument " + parsed->positional.front() : parsed.error());
    }
    const fs::path dir = parsed->get("--models-dir").value_or(models_dir().string());
    (void)std::printf("Models tunvord can pull (into %s):\n", dir.c_str());
    for (const auto& m : catalog()) {
        const bool have = fs::exists(model_path(dir, m));
        (void)std::printf("  %-18s %6llu MiB  %s  %.*s/%.*s%s\n", std::string(m.name).c_str(),
                          static_cast<unsigned long long>(m.size >> 20U), std::string(m.licence).c_str(),
                          static_cast<int>(m.repo.size()), m.repo.data(), static_cast<int>(m.file.size()),
                          m.file.data(), have ? "  (downloaded)" : "");
    }
    return 0;
}

int pull_command(std::span<const std::string_view> args) {
    auto parsed = parse_flags(args, {"--help"}, {"--models-dir", "--ca-file"});
    if (!parsed) {
        return usage_error(parsed.error());
    }
    if (parsed->has("--help")) {
        (void)std::fwrite(kPullHelp.data(), 1, kPullHelp.size(), stdout);
        return 0;
    }
    if (parsed->positional.size() != 1) {
        return usage_error("pull takes one model name (tunvord models lists them)");
    }
    const CatalogEntry* entry = find_model(parsed->positional.front());
    if (entry == nullptr) {
        return usage_error(parsed->positional.front() +
                           " isn't a model tunvord can pull (tunvord models lists them)");
    }
    PullOptions options;
    options.dir = parsed->get("--models-dir").value_or(models_dir().string());
    options.ca_file = parsed->get("--ca-file").value_or("");
    if (const char* env = std::getenv("SSL_CERT_FILE"); options.ca_file.empty() && env != nullptr) {
        options.ca_file = env;
    }
    options.progress = progress_printer(std::string(entry->name));
    auto path = pull(*entry, options);
    if (!path) {
        (void)std::fprintf(stderr, "tunvord: %s\n", path.error().message.c_str());
        return 1;
    }
    (void)std::printf("%s: checked, at %s\n", std::string(entry->name).c_str(), path->c_str());
    return 0;
}

int verify_command(std::span<const std::string_view> args) {
    auto parsed = parse_flags(args, {"--help"}, {"--models-dir", "--sha256"});
    if (!parsed) {
        return usage_error(parsed.error());
    }
    if (parsed->has("--help")) {
        (void)std::fwrite(kVerifyHelp.data(), 1, kVerifyHelp.size(), stdout);
        return 0;
    }
    if (parsed->positional.empty()) {
        return usage_error("verify takes model names or files");
    }
    const fs::path dir = parsed->get("--models-dir").value_or(models_dir().string());
    const auto expected = parsed->get("--sha256");
    int status = 0;
    for (const auto& arg : parsed->positional) {
        fs::path file = arg;
        const CatalogEntry* entry = nullptr;
        if (!fs::exists(file)) {
            entry = find_model(arg);
            if (entry == nullptr) {
                (void)std::fprintf(stderr, "tunvord: %s is neither a file nor a model name\n", arg.c_str());
                status = 1;
                continue;
            }
            file = model_path(dir, *entry);
        }
        const auto start = std::chrono::steady_clock::now();
        auto digest = server::sha256_file(file);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (!digest) {
            (void)std::fprintf(stderr, "tunvord: %s\n", digest.error().message.c_str());
            status = 1;
            continue;
        }
        const auto size = fs::file_size(file);
        if (entry == nullptr && !expected) {
            for (const auto& m : catalog()) {
                if (m.size == size && m.sha256 == *digest) {
                    entry = &m;
                }
            }
        }
        const double mib_s = static_cast<double>(size) / (1024.0 * 1024.0) / std::max(seconds, 1e-9);
        const bool has_pin = expected.has_value() || entry != nullptr;
        const bool ok = expected ? *digest == *expected : entry != nullptr && *digest == entry->sha256;
        std::string verdict = "has no pin to compare with";
        if (has_pin) {
            verdict = std::string(ok ? "matches " : "DOES NOT MATCH ") +
                      (expected ? "the given hash" : std::string(entry->name) + "'s pin");
        }
        (void)std::printf("%s  %s  %s (%.1f s, %.0f MiB/s)\n", digest->c_str(), file.c_str(), verdict.c_str(),
                          seconds, mib_s);
        if (has_pin && !ok) {
            status = 1;
        }
    }
    return status;
}

int run(std::span<const std::string_view> args) {
    if (args.size() == 1 && args[0] == "--version") {
        const int written = std::printf("tunvord %.*s\n", static_cast<int>(version.size()), version.data());
        return written < 0 ? 1 : 0;
    }
    if (!args.empty()) {
        if (args[0] == "serve") {
            return serve(args.subspan(1));
        }
        if (args[0] == "pull") {
            return pull_command(args.subspan(1));
        }
        if (args[0] == "verify") {
            return verify_command(args.subspan(1));
        }
        if (args[0] == "audit") {
            return audit_command(args.subspan(1));
        }
        if (args[0] == "capture" || args[0] == "score") {
            return offline_command(args[0], args.subspan(1));
        }
        if (args[0] == "models") {
            return models_command(args.subspan(1));
        }
    }
    (void)std::fputs(
        "Usage: tunvord serve --model FILE|NAME [options]\n"
        "       tunvord capture --model FILE|NAME --layers L,... --input FILE.jsonl --output DIR\n"
        "       tunvord score --model FILE|NAME --probe FILE --input FILE.jsonl --output FILE.jsonl\n"
        "       tunvord audit verify DIR\n"
        "       tunvord pull NAME\n"
        "       tunvord verify NAME|FILE...\n"
        "       tunvord models\n"
        "       tunvord --version\n",
        stderr);
    return 2;
}

}  // namespace tunvord::cli
