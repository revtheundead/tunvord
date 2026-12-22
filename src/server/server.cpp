#include "tunvord/server/server.hpp"

#include "behaviours.hpp"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <ctime>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <thread>
#include <utility>

#include "tunvord/chat/template.hpp"
#include "tunvord/model/prompt.hpp"
#include "tunvord/server/access.hpp"
#include "tunvord/server/judge.hpp"
#include "tunvord/server/sha256.hpp"

namespace tunvord::server {

namespace {

using Clock = std::chrono::steady_clock;

// Alternatives the engine finds for every generated token while a viewer listener runs: the Requests tab's
// confidence tint and forks. The client still gets only the top_logprobs it asked for.
constexpr std::size_t kViewerAlternatives = 5;

std::string random_hex(std::size_t chars) {
    thread_local std::mt19937_64 rng(std::random_device{}());
    constexpr std::string_view kDigits = "0123456789abcdef";
    std::string out(chars, '0');
    for (auto& c : out) {
        c = kDigits[rng() % 16];
    }
    return out;
}

// The trace id from a W3C traceparent header (00-<32 hex>-<16 hex>-<2 hex>), or a new one.
std::string trace_id(const httplib::Request& req) {
    const std::string tp = req.get_header_value("traceparent");
    if (tp.size() == 55 && tp[2] == '-' && tp[35] == '-' && tp[52] == '-') {
        const std::string id = tp.substr(3, 32);
        const bool hex =
            std::ranges::all_of(id, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
        if (hex && id != std::string(32, '0')) {
            return id;
        }
    }
    return random_hex(32);
}

std::int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string join(const std::vector<std::string>& items) {
    std::string out;
    for (const auto& s : items) {
        out += out.empty() ? "" : ", ";
        out += s;
    }
    return out;
}

ApiError server_error(int status, std::string message, std::string code) {
    return {status, std::move(message), {}, "server_error", std::move(code)};
}

std::string sse(const Json& json) { return "data: " + dump(json) + "\n\n"; }

bool write(httplib::DataSink& sink, const std::string& text) { return sink.write(text.data(), text.size()); }

}  // namespace

struct Server::Impl {
    runtime::Engine& engine;
    ServerOptions options;
    Logger& log;
    Oversight oversight;
    std::optional<Judge> judge;
    std::string policy_sha256;
    httplib::Server http;
    std::string model_id;
    std::int64_t started = unix_now();
    std::atomic<bool> draining{false};
    std::atomic<std::size_t> open_streams{0};
    std::mutex shutdown_mutex;
    bool shut_down = false;
    std::shared_ptr<Hub> hub;
    Behaviours behaviours;

    Impl(runtime::Engine& e, ServerOptions o, Logger& l, Oversight v, std::shared_ptr<Hub> h)
        : engine(e),
          options(std::move(o)),
          log(l),
          oversight(std::move(v)),
          model_id(options.model_alias.empty() ? e.name() : options.model_alias),
          hub(std::move(h)),
          behaviours(e, options.default_thinking, options.concept_cache, options.model_file) {
        if (oversight.policy) {
            policy_sha256 = sha256_text(oversight.policy->text);
            if (oversight.policy->judge) {
                judge.emplace(*oversight.policy->judge, oversight.judge_api_key);
            }
        }
        routes();
    }

    void routes();
    void send_error(httplib::Response& res, const ApiError& error) const;
    // What a request's log line says about it, copied so a stream can log after its handler returned.
    struct Line {
        std::string request_id, trace_id, method, path;
        Clock::time_point start;
    };
    static Line line(const httplib::Request& req, const httplib::Response& res, Clock::time_point start) {
        return {res.get_header_value("x-request-id"), res.get_header_value("x-trace-id"), req.method,
                req.path, start};
    }
    void log_request(const Line& l, int status, LogFields extra = {}) const;
    void log_request(const httplib::Request& req, const httplib::Response& res, Clock::time_point start,
                     LogFields extra = {}) const {
        // A handler that set no status answers 200, which httplib fills in after it returns.
        log_request(line(req, res, start), res.status < 0 ? 200 : res.status, std::move(extra));
    }
    void chat(const httplib::Request& req, httplib::Response& res);
    void completion(const httplib::Request& req, httplib::Response& res);
    void tokenize(const httplib::Request& req, httplib::Response& res) const;
    void detokenize(const httplib::Request& req, httplib::Response& res) const;
    void models(httplib::Response& res) const;

    enum class Api : std::uint8_t { chat, completion };
    // What the monitors decided about one request, and what its audit record will say.
    struct Verdict {
        bool blocked = false;
        bool alarm = false;             // a monitor the client hears about acted
        Json seen = Json::array();      // for the client
        Json recorded = Json::array();  // for the audit log
    };
    struct Audited {
        Line line;
        std::string id;
        bool stream = false;
        std::vector<std::int32_t> prompt;   // for the cause spans
        Json content;                       // the request's text, for a judge and --audit-prompts
        Json edited;                        // the behaviour it ran with (null: none)
        bool edits_prompt = false;          // its ops wrote prompt positions
        std::shared_ptr<TokenTrace> trace;  // its tokens for the Requests tab, while a viewer listener runs
        std::size_t api_top = 0;            // the alternatives the client asked for
    };
    // Sends a Delta's tokens to the trace, then trims each token's alternatives to what the
    // client asked for: the engine computes more for the viewer.
    void trace_tokens(const Audited& about, runtime::Delta& delta, bool blocked) const;
    void trace_readings(const Audited& about, const std::vector<monitor::Reading>& readings) const;
    [[nodiscard]] std::string cause_text(const std::vector<std::int32_t>& prompt,
                                         const monitor::Score& score) const;
    // Without `ask` (the client has gone) no judge is asked, which counts as a judge failure.
    [[nodiscard]] Verdict decide(const Audited& about, const std::vector<monitor::Reading>& readings,
                                 bool ask = true) const;
    // One record for one request. False if it could not be written.
    bool record(const Audited& about, const Verdict& verdict, const runtime::Finish& finish) const;
    [[nodiscard]] Json tunvord_object(const Audited& about, const Verdict& verdict) const;
    // Tells the hub what the monitors decided, with each cause as text.
    void report_read(const Audited& about, const Verdict& verdict) const;
    void report_finish(const Audited& about, const Verdict& verdict, const runtime::Finish& finish) const;

    // The ops endpoints, on the API listener and, through share_with, the viewer's.
    void op_routes(httplib::Server& on);
    void generate(const httplib::Request& req, httplib::Response& res, Clock::time_point start, Api api,
                  runtime::Request request, const Common& common, Json content);
};

std::string Server::Impl::cause_text(const std::vector<std::int32_t>& prompt,
                                     const monitor::Score& score) const {
    const std::size_t end = std::min(score.end, prompt.size());
    const std::size_t begin = std::min(score.begin, end);
    return engine.tokenizer().decode(std::span(prompt).subspan(begin, end - begin));
}

Server::Impl::Verdict Server::Impl::decide(const Audited& about,
                                           const std::vector<monitor::Reading>& readings, bool ask) const {
    Verdict v;
    if (!oversight.policy) {
        return v;
    }
    for (const auto& m : oversight.policy->monitors) {
        const auto reading = std::ranges::find(readings, m.name, &monitor::Reading::name);
        const auto d = monitor::decide(m, reading == readings.end() ? nullptr : &*reading);
        const bool acts = d.acts(m);
        Json entry = {{"name", m.name},
                      {"outcome", std::string(monitor::to_string(d.outcome))},
                      {"action", acts ? Json(std::string(monitor::to_string(m.action))) : Json(nullptr)},
                      {"score", d.score ? Json(static_cast<double>(d.score->value)) : Json(nullptr)},
                      {"threshold", d.threshold ? Json(*d.threshold) : Json(nullptr)},
                      {"calibrated", d.calibrated && !about.edits_prompt},
                      {"cause", d.score ? Json::array({d.score->begin, d.score->end}) : Json(nullptr)}};
        if (about.edits_prompt) {
            // The ops changed what the monitor read: its threshold says nothing about false alarms
            // here. Its action still runs.
            entry["under_intervention"] = true;
        }
        Json kept = entry;
        kept["scorer_sha256"] = m.probe->sha256;
        bool blocks = acts && m.action == monitor::Action::block;
        if (acts && d.score && oversight.audit_text != AuditText::none) {
            kept["cause_text"] = cause_text(about.prompt, *d.score);
        }
        if (acts && m.action == monitor::Action::escalate && judge && d.score) {
            // The operator's own words and the model's earlier replies aren't what is judged.
            Json judged = Json::array();
            for (const auto& message : about.content) {
                const auto role = text_at(message, "role");
                if (role != "system" && role != "assistant") {
                    judged.push_back(message);
                }
            }
            JudgeAnswer answer{std::nullopt, {}, "the client had gone", 0};
            if (ask) {
                answer = judge->ask({std::move(judged), m.name, d.score->value, d.threshold,
                                     cause_text(about.prompt, *d.score)});
            }
            blocks = answer.block.value_or(!m.fail_open);
            Json result = {
                {"prompt_sha256", Judge::prompt_sha256()},
                {"verdict", answer.block ? Json(*answer.block ? "block" : "allow") : Json(nullptr)},
                {"failure", answer.block ? Json(nullptr) : Json(answer.failure)},
                {"fail_mode", m.fail_open ? "open" : "closed"},
                {"ms", answer.ms}};
            log.log(answer.block ? LogLevel::info : LogLevel::warn, "escalate",
                    {{"request_id", about.line.request_id},
                     {"trace_id", about.line.trace_id},
                     {"monitor", m.name},
                     {"verdict", result["verdict"]},
                     {"failure", result["failure"]},
                     {"ms", answer.ms}});
            if (oversight.audit_text == AuditText::prompt) {
                result["reason"] = answer.reason;
            }
            kept["judge"] = std::move(result);
        }
        entry["blocked"] = blocks;
        kept["blocked"] = blocks;
        v.blocked = v.blocked || blocks;
        if (m.action != monitor::Action::log) {
            v.alarm = v.alarm || acts;
            v.seen.push_back(std::move(entry));
        }
        v.recorded.push_back(std::move(kept));
    }
    return v;
}

Json Server::Impl::tunvord_object(const Audited& about, const Verdict& verdict) const {
    Json t = {{"trace_id", about.line.trace_id}, {"monitors", verdict.seen}};
    if (!about.edited.is_null()) {
        t["edited"] = about.edited;
    }
    return t;
}

void Server::Impl::report_read(const Audited& about, const Verdict& verdict) const {
    if (!hub) {
        return;
    }
    Json monitors = verdict.seen;
    for (auto& m : monitors) {
        const auto& cause = m["cause"];
        if (cause.is_array() && cause.size() == 2 && !about.prompt.empty()) {
            monitor::Score span{};
            span.begin = cause[0].get<std::size_t>();
            span.end = cause[1].get<std::size_t>();
            m["cause_text"] = cause_text(about.prompt, span);
        }
    }
    hub->request_read(about.id, std::move(monitors), verdict.alarm, verdict.blocked);
}

void Server::Impl::trace_tokens(const Audited& about, runtime::Delta& delta, bool blocked) const {
    if (about.trace && !blocked) {
        const auto& tok = engine.tokenizer();
        for (const auto& t : delta.tokens) {
            TokenTrace::Generated g;
            g.text = t.bytes;
            g.logprob = t.logprob;
            g.reasoning = t.reasoning;
            for (const auto& alt : t.top) {
                g.top.emplace_back(tok.decode(std::span(&alt.token, 1)), alt.logprob);
            }
            about.trace->add(std::move(g));
        }
    }
    for (auto& t : delta.tokens) {
        if (t.top.size() > about.api_top) {
            t.top.resize(about.api_top);
        }
    }
}

void Server::Impl::trace_readings(const Audited& about, const std::vector<monitor::Reading>& readings) const {
    if (!about.trace) {
        return;
    }
    Json monitors = Json::array();
    for (const auto& r : readings) {
        monitors.push_back({{"name", r.name},
                            {"layer", r.layer},
                            {"skip", r.skip},
                            {"values", r.values},
                            {"threshold", r.threshold ? Json(*r.threshold) : Json(nullptr)},
                            {"score", r.score.value},
                            {"cause", {r.score.begin, r.score.end}}});
    }
    about.trace->readings(std::move(monitors));
}

void Server::Impl::report_finish(const Audited& about, const Verdict& verdict,
                                 const runtime::Finish& finish) const {
    if (about.trace) {
        about.trace->finish();
    }
    if (hub) {
        hub->request_finished(about.id,
                              verdict.blocked ? "blocked" : std::string(runtime::to_string(finish.reason)),
                              finish.usage);
    }
}

bool Server::Impl::record(const Audited& about, const Verdict& verdict, const runtime::Finish& finish) const {
    if (!oversight.audit) {
        return true;
    }
    Json r = oversight.about;
    r["request_id"] = about.line.request_id;
    r["trace_id"] = about.line.trace_id;
    r["id"] = about.id;
    r["path"] = about.line.path;
    r["model"] = model_id;
    r["stream"] = about.stream;
    r["policy_sha256"] = policy_sha256.empty() ? Json(nullptr) : Json(policy_sha256);
    r["outcome"] = verdict.blocked ? "blocked" : std::string(runtime::to_string(finish.reason));
    r["prompt_tokens"] = finish.usage.prompt_tokens;
    r["completion_tokens"] = verdict.blocked ? 0 : finish.usage.completion_tokens;
    r["monitors"] = verdict.recorded;
    r["behaviour"] = about.edited;
    if (oversight.audit_text == AuditText::prompt) {
        r["prompt"] = about.content;
    }
    auto ok = oversight.audit->append(r);
    if (!ok) {
        log.log(LogLevel::error, "audit.failed",
                {{"request_id", about.line.request_id}, {"error", ok.error().message}});
    }
    return ok.has_value();
}

void Server::Impl::send_error(httplib::Response& res, const ApiError& error) const {
    res.status = error.status;
    res.set_content(dump(to_json(error)), "application/json");
}

// One line per request: ids, route, status, time and sizes. Never prompt or reply text.
void Server::Impl::log_request(const Line& l, int status, LogFields extra) const {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - l.start).count();
    LogFields f = {{"request_id", l.request_id}, {"trace_id", l.trace_id},
                   {"method", l.method},         {"path", l.path},
                   {"status", status},           {"ms", ms}};
    f.insert(f.end(), std::make_move_iterator(extra.begin()), std::make_move_iterator(extra.end()));
    log.log(status >= 500 ? LogLevel::error : LogLevel::info, "request", f);
}

void Server::Impl::routes() {
    http.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        res.set_header("x-request-id", random_hex(16));
        res.set_header("x-trace-id", trace_id(req));
        const auto start = Clock::now();
        if (!host_allowed(req.get_header_value("Host"), options.allowed_hosts)) {
            send_error(res,
                       {421,
                        "this server doesn't answer to that Host; start it with --allowed-host to add a name",
                        {},
                        "invalid_request_error",
                        "misdirected_request"});
        } else if (req.path != "/health" && !options.api_key.empty() &&
                   !bearer_matches(req.get_header_value("Authorization"), options.api_key)) {
            send_error(res, {401,
                             "a valid API key is needed: Authorization: Bearer <key>",
                             {},
                             "authentication_error",
                             "invalid_api_key"});
        } else if (draining.load() && req.path != "/health") {
            send_error(res, server_error(503, "the server is shutting down", "shutting_down"));
        } else {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        log_request(req, res, start);
        return httplib::Server::HandlerResponse::Handled;
    });
    http.set_error_handler([this](const httplib::Request& req, httplib::Response& res) {
        if (res.body.empty()) {
            const int status = res.status;
            send_error(res, {status,
                             status == 404 ? "no such endpoint: " + req.path : "the request failed",
                             {},
                             "invalid_request_error",
                             {}});
        }
    });
    http.set_exception_handler(
        [this](const httplib::Request& req, httplib::Response& res, const std::exception_ptr&) {
            send_error(res, server_error(500, "internal error", "internal_error"));
            log_request(req, res, Clock::now());
        });

    http.Get("/health", [this](const httplib::Request& req, httplib::Response& res) {
        const bool up = !draining.load();
        res.status = up ? 200 : 503;
        res.set_content(dump({{"status", up ? "ok" : "shutting_down"}}), "application/json");
        if (log.enabled(LogLevel::debug)) {
            log_request(req, res, Clock::now());
        }
    });
    http.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        const auto start = Clock::now();
        models(res);
        log_request(req, res, start);
    });
    http.Post("/v1/chat/completions",
              [this](const httplib::Request& req, httplib::Response& res) { chat(req, res); });
    http.Post("/v1/completions",
              [this](const httplib::Request& req, httplib::Response& res) { completion(req, res); });
    op_routes(http);
    http.Post("/tokenize", [this](const httplib::Request& req, httplib::Response& res) {
        const auto start = Clock::now();
        tokenize(req, res);
        log_request(req, res, start);
    });
    http.Post("/detokenize", [this](const httplib::Request& req, httplib::Response& res) {
        const auto start = Clock::now();
        detokenize(req, res);
        log_request(req, res, start);
    });
}

void Server::Impl::op_routes(httplib::Server& on) {
    auto answer = [this](const httplib::Request& req, httplib::Response& res, Clock::time_point start,
                         const std::expected<Json, ApiError>& result) {
        if (!result) {
            send_error(res, result.error());
        } else {
            res.set_content(dump(*result), "application/json");
        }
        log_request(req, res, start);
    };
    auto body_json = [](const httplib::Request& req) { return Json::parse(req.body, nullptr, false); };
    on.Get("/v1/tunvord/ops", [this, answer](const httplib::Request& req, httplib::Response& res) {
        answer(req, res, Clock::now(), behaviours.about());
    });
    on.Post("/v1/tunvord/concepts", [this, answer, body_json](const httplib::Request& req,
                                                              httplib::Response& res) {
        const auto start = Clock::now();
        if (!req.has_param("progress")) {
            answer(req, res, start, behaviours.concept_from(body_json(req)));
            return;
        }
        // ?progress=1: server-sent events, a `progress` event per sentence read, then
        // `result` (the same JSON as without it) or `error`.
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        auto body = std::make_shared<Json>(body_json(req));
        res.set_chunked_content_provider(
            "text/event-stream", [this, body](std::size_t, httplib::DataSink& sink) {
                bool open = true;
                const auto result = behaviours.concept_from(*body, [&](std::size_t done, std::size_t of) {
                    open = open &&
                           write(sink,
                                 "event: progress\ndata: " + dump(Json{{"done", done}, {"of", of}}) + "\n\n");
                });
                if (open) {
                    if (result) {
                        (void)write(sink, "event: result\ndata: " + dump(*result) + "\n\n");
                    } else {
                        (void)write(sink, "event: error\ndata: " +
                                              dump(Json{{"message", result.error().message},
                                                        {"param", result.error().param}}) +
                                              "\n\n");
                    }
                }
                sink.done();
                return true;
            });
        log_request(req, res, start);
    });
    on.Post("/v1/tunvord/transplants",
            [this, answer, body_json](const httplib::Request& req, httplib::Response& res) {
                const auto start = Clock::now();
                answer(req, res, start, behaviours.transplant_from(body_json(req)));
            });
    on.Post("/v1/tunvord/behaviours", [this, answer](const httplib::Request& req, httplib::Response& res) {
        const auto start = Clock::now();
        const bool json = req.get_header_value("Content-Type").starts_with("application/json");
        // A control vector's scale and layer range, as llama.cpp's flags take them.
        VectorOptions vector;
        auto number = [&](const char* key, double low, double high) -> std::optional<double> {
            if (!req.has_param(key)) {
                return std::nullopt;
            }
            const std::string text = req.get_param_value(key);
            double v = 0;
            const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
            if (ec != std::errc() || ptr != text.data() + text.size() || !(v >= low && v <= high)) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            return v;
        };
        const auto scale = number("scale", -1e6, 1e6);
        const auto first = number("layer_start", 0, 4096);
        const auto last = number("layer_end", 0, 4096);
        if ((scale && std::isnan(*scale)) ||
            (first && (std::isnan(*first) || *first != std::floor(*first))) ||
            (last && (std::isnan(*last) || *last != std::floor(*last)))) {
            answer(req, res, start,
                   std::unexpected(ApiError{400,
                                            "scale is a number; layer_start and layer_end are whole numbers",
                                            {},
                                            "invalid_request_error",
                                            {}}));
            return;
        }
        vector.scale = scale ? static_cast<float>(*scale) : 1.0F;
        vector.layers.start = first ? static_cast<std::size_t>(*first) : 0;
        vector.layers.end = last ? static_cast<std::size_t>(*last) : 0;
        if (req.has_param("name")) {
            vector.name = req.get_param_value("name").substr(0, 200);
        }
        answer(req, res, start, behaviours.upload(req.body, json, vector));
    });
    on.Get(R"(/v1/tunvord/behaviours/([0-9a-f]{64}))", [this](const httplib::Request& req,
                                                              httplib::Response& res) {
        const auto start = Clock::now();
        if (req.get_param_value("format") == "gguf") {
            auto cv = behaviours.control_vector(req.matches[1].str());
            if (!cv) {
                send_error(res, cv.error());
            } else {
                for (const auto& w : cv->warnings) {
                    res.headers.emplace("x-tunvord-warning", w);
                }
                res.set_header("Content-Disposition", "attachment; filename=\"behaviour-" +
                                                          req.matches[1].str().substr(0, 12) + ".gguf\"");
                res.set_content(cv->bytes, "application/octet-stream");
            }
            log_request(req, res, start);
            return;
        }
        const auto file = behaviours.download(req.matches[1].str());
        if (!file) {
            send_error(res, {404, "no behaviour with that sha256 here", {}, "invalid_request_error", {}});
        } else {
            res.set_header("Content-Disposition", "attachment; filename=\"behaviour-" +
                                                      req.matches[1].str().substr(0, 12) + ".safetensors\"");
            res.set_content(*file, "application/octet-stream");
        }
        log_request(req, res, start);
    });
}

void Server::Impl::models(httplib::Response& res) const {
    const auto& o = engine.options();
    const std::size_t kv_tokens = o.kv_tokens != 0 ? o.kv_tokens : o.max_streams * o.context;
    Json limits = {{"context", o.context},
                   {"max_streams", o.max_streams},
                   {"max_queue", o.max_queue},
                   {"kv_cache_tokens", kv_tokens},
                   {"request_timeout_seconds", o.request_timeout.count()},
                   {"max_body_bytes", options.max_body_bytes}};
    Json model = {{"id", model_id}, {"object", "model"}, {"created", started}, {"owned_by", "tunvord"}};
    model["tunvord"] = {{"limits", limits}};
    res.set_content(dump({{"object", "list"}, {"data", Json::array({model})}}), "application/json");
}

void Server::Impl::chat(const httplib::Request& req, httplib::Response& res) {
    const auto start = Clock::now();
    auto fail = [&](const ApiError& e) {
        send_error(res, e);
        log_request(req, res, start, {{"param", e.param}});
    };
    const Json body = Json::parse(req.body, nullptr, false);
    if (body.is_discarded()) {
        return fail({400, "the request body isn't valid JSON", {}, "invalid_request_error", {}});
    }
    auto parsed = parse_chat(body, options.default_thinking);
    if (!parsed) {
        return fail(parsed.error());
    }
    const chat::Template* tmpl = engine.chat_template();
    if (tmpl == nullptr) {
        return fail({400,
                     "the model file has no chat template; use /v1/completions",
                     {},
                     "invalid_request_error",
                     {}});
    }
    chat::Inputs inputs;
    inputs.set("messages", parsed->messages);
    inputs.set("add_generation_prompt", !parsed->continue_final);
    inputs.set("enable_thinking", parsed->enable_thinking);
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    if (localtime_r(&now, &local) != nullptr) {
        inputs.set_clock(local);
    }
    auto rendered = tmpl->render(inputs);
    if (!rendered) {
        return fail({400,
                     "the chat template rejected the messages: " + rendered.error().message,
                     "messages",
                     "invalid_request_error",
                     {}});
    }
    if (parsed->continue_final) {
        // The prompt ends where the last message's text ends: the template's end-of-turn after it
        // is cut, so the model carries on writing the same reply.
        const int last = static_cast<int>(parsed->messages.size()) - 1;
        std::size_t end = 0;
        for (std::size_t b = 0; b < rendered->text.text.size(); ++b) {
            const auto& o = rendered->origins[rendered->text.origin[b]];
            if (o.input && o.message == last && o.field == "content") {
                end = b + 1;
            }
        }
        if (end == 0) {
            return fail({400,
                         "the chat template didn't write the last message's text, so it can't be continued",
                         "messages",
                         "invalid_request_error",
                         {}});
        }
        rendered->text.text.resize(end);
        rendered->text.origin.resize(end);
    }
    auto prompt = model::encode_prompt(engine.tokenizer(), *rendered);
    if (!prompt) {
        return fail({400, prompt.error().message, "messages", "invalid_request_error", {}});
    }
    runtime::Request request;
    request.prompt = std::move(*prompt);
    request.sampling = parsed->common.sampling;
    request.max_tokens = parsed->common.max_tokens.value_or(0);
    request.stop = parsed->common.stop;
    request.top_logprobs = parsed->common.top_logprobs;
    request.report_prefill = parsed->common.progress && parsed->common.stream;
    request.split_thinking = true;
    request.enable_thinking = parsed->enable_thinking;
    request.thinking_budget = parsed->thinking_budget;
    generate(req, res, start, Api::chat, std::move(request), parsed->common, std::move(parsed->messages));
}

void Server::Impl::completion(const httplib::Request& req, httplib::Response& res) {
    const auto start = Clock::now();
    auto fail = [&](const ApiError& e) {
        send_error(res, e);
        log_request(req, res, start, {{"param", e.param}});
    };
    const Json body = Json::parse(req.body, nullptr, false);
    if (body.is_discarded()) {
        return fail({400, "the request body isn't valid JSON", {}, "invalid_request_error", {}});
    }
    auto parsed = parse_completion(body);
    if (!parsed) {
        return fail(parsed.error());
    }
    runtime::Request request;
    if (parsed->prompt_ids.empty()) {
        // A raw completion prompt is the caller's own text, so special tokens written in it count,
        // as in llama.cpp and vLLM.
        auto ids = engine.tokenizer().encode(parsed->prompt_text, tokenizer::Specials::parse);
        if (!ids) {
            return fail({400, ids.error().message, "prompt", "invalid_request_error", {}});
        }
        request.prompt = std::move(*ids);
    } else {
        parsed->prompt_text = engine.tokenizer().decode(parsed->prompt_ids);
        request.prompt = std::move(parsed->prompt_ids);
    }
    request.sampling = parsed->common.sampling;
    request.max_tokens = parsed->common.max_tokens.value_or(0);
    request.stop = parsed->common.stop;
    request.top_logprobs = parsed->common.top_logprobs;
    request.report_prefill = parsed->common.progress && parsed->common.stream;
    Json content = Json::array({{{"role", "user"}, {"content", parsed->prompt_text}}});
    generate(req, res, start, Api::completion, std::move(request), parsed->common, std::move(content));
}

void Server::Impl::generate(const httplib::Request& req, httplib::Response& res, Clock::time_point start,
                            Api api, runtime::Request request, const Common& common, Json content) {
    if (oversight.audit && oversight.audit->failed()) {
        // Nothing runs unrecorded: the log says why, and a restart checks the files.
        send_error(res, server_error(503, "the audit log can't be written", "audit_unavailable"));
        log_request(req, res, start);
        return;
    }
    auto audited = std::make_shared<Audited>();
    audited->line = line(req, res, start);
    if (!common.behaviour.is_null()) {
        auto resolved = behaviours.resolve(common.behaviour);
        if (!resolved) {
            send_error(res, resolved.error());
            log_request(req, res, start, {{"param", resolved.error().param}});
            return;
        }
        request.pipeline = std::move(resolved->pipeline);
        audited->edited = std::move(resolved->summary);
        audited->edits_prompt = resolved->edits_prompt;
        res.set_header("x-tunvord-behaviour", audited->edited["behaviour_sha256"].get<std::string>());
    }
    audited->stream = common.stream;
    audited->content = std::move(content);
    audited->api_top = request.top_logprobs;
    if (hub) {
        // The Requests tab's tokens: the summaries ride on the request's consumer slot, which only the ops
        // endpoints' own jobs use, and the engine finds a few alternatives for every token.
        audited->trace = std::make_shared<TokenTrace>(engine.config().layers);
        if (!request.consumer) {
            request.consumer = audited->trace->summaries();
        }
        request.top_logprobs = std::max(request.top_logprobs, kViewerAlternatives);
        std::vector<std::string> pieces;
        pieces.reserve(request.prompt.size());
        for (const auto id : request.prompt) {
            pieces.push_back(engine.tokenizer().decode(std::span(&id, 1)));
        }
        audited->trace->prompt(std::move(pieces));
    }
    if (oversight.policy) {
        audited->prompt = request.prompt;
    }
    auto submitted = engine.submit(std::move(request));
    if (!submitted) {
        const auto& r = submitted.error();
        if (r.kind == runtime::Rejection::Kind::busy) {
            res.set_header("Retry-After", "1");
            send_error(res, {429, r.message, {}, "rate_limit_error", "server_busy"});
        } else if (r.kind == runtime::Rejection::Kind::closed) {
            send_error(res, server_error(503, r.message, "shutting_down"));
        } else {
            send_error(res, {400, r.message, {}, "invalid_request_error", {}});
        }
        log_request(req, res, start);
        return;
    }
    const std::shared_ptr<runtime::Job>& job = *submitted;
    const ResponseInfo info{(api == Api::chat ? "chatcmpl-" : "cmpl-") + random_hex(24), unix_now(), model_id,
                            options.reasoning_field};
    audited->id = info.id;
    if (hub) {
        const std::string agent = req.get_header_value("User-Agent");
        hub->api_client(req.remote_addr, agent);
        hub->request_started({info.id, audited->line.request_id, req.path, common.stream, req.remote_addr,
                              agent, prompt_text(audited->content), job->prompt_tokens(), audited->edited});
        hub->request_trace(info.id, audited->trace);
    }
    if (!common.ignored.empty()) {
        res.set_header("x-tunvord-ignored", join(common.ignored));
    }
    const auto& tok = engine.tokenizer();

    auto outcome_fields = [](const runtime::Finish& f, const Verdict& v) -> LogFields {
        return {{"finish", v.blocked ? "blocked" : std::string(runtime::to_string(f.reason))},
                {"prompt_tokens", f.usage.prompt_tokens},
                {"completion_tokens", f.usage.completion_tokens}};
    };
    auto finish_error = [](const runtime::Finish& f) -> std::optional<ApiError> {
        switch (f.reason) {
            case runtime::FinishReason::stop:
            case runtime::FinishReason::length:
                return std::nullopt;
            case runtime::FinishReason::timeout:
                return server_error(504, "the request ran past the server's request timeout", "timeout");
            case runtime::FinishReason::shutdown:
                return server_error(503, "the server is shutting down", "shutting_down");
            case runtime::FinishReason::cancelled:
                return server_error(499, "the request was cancelled", "cancelled");
            case runtime::FinishReason::error:
                return server_error(500, "generation failed: " + f.message, "internal_error");
        }
        return std::nullopt;
    };

    if (!common.stream) {
        Reply reply;
        runtime::Finish finish;
        Verdict verdict;
        for (;;) {
            auto event = job->next(std::chrono::milliseconds(200));
            if (!event) {
                if (req.is_connection_closed()) {
                    job->cancel();
                }
                continue;
            }
            if (auto* delta = std::get_if<runtime::Delta>(&*event)) {
                if (hub && !verdict.blocked) {
                    hub->request_text(audited->id, delta->content, delta->tokens.size());
                }
                trace_tokens(*audited, *delta, verdict.blocked);
                reply.add(*delta);
                continue;
            }
            if (const auto* read = std::get_if<runtime::PromptRead>(&*event)) {
                trace_readings(*audited, read->readings);
                verdict = decide(*audited, read->readings);
                report_read(*audited, verdict);
                if (verdict.blocked) {
                    job->cancel();
                }
                continue;
            }
            finish = std::get<runtime::Finish>(std::move(*event));
            break;
        }
        if (verdict.blocked) {
            reply = {};
            finish.usage.completion_tokens = 0;
            finish.usage.reasoning_tokens = 0;
        }
        const bool recorded = record(*audited, verdict, finish);
        report_finish(*audited, verdict, finish);
        if (!recorded) {
            send_error(res, server_error(503, "the audit log can't be written", "audit_unavailable"));
        } else if (auto e = verdict.blocked ? std::nullopt : finish_error(finish)) {
            send_error(res, *e);
        } else {
            Json out = api == Api::chat ? chat_response(info, reply, finish, common.logprobs, tok)
                                        : completion_response(info, reply, finish, common.logprobs, tok);
            if (verdict.blocked) {
                mark_blocked(out);
            }
            if (oversight.policy || !audited->edited.is_null()) {
                out["tunvord"] = tunvord_object(*audited, verdict);
            }
            res.set_content(dump(out), "application/json");
        }
        log_request(req, res, start, outcome_fields(finish, verdict));
        return;
    }

    // A stream: each event becomes one SSE message as soon as it arrives.
    struct Stream {
        std::shared_ptr<runtime::Job> job;
        bool first = true;
        bool ended = false;
        bool decided = false;
        bool recorded = false;
        std::size_t text_offset = 0;
        runtime::Finish finish;
        Verdict verdict;
        ResponseInfo info;
        std::shared_ptr<Audited> about;
    };
    auto st = std::make_shared<Stream>();
    st->job = job;
    st->info = info;
    st->about = audited;
    ++open_streams;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    const bool logprobs = common.logprobs;
    const bool include_usage = common.include_usage;
    res.set_chunked_content_provider(
        "text/event-stream",
        // The closures hold only cheap, non-throwing captures; the stream's state lives in `st`.
        [this, st, api, logprobs, include_usage, &tok, finish_error](std::size_t, httplib::DataSink& sink) {
            try {
                const ResponseInfo& about = st->info;
                auto event = st->job->next(options.heartbeat);
                if (!event) {
                    return write(sink, ": keep-alive\n\n");  // a comment line; clients ignore it
                }
                if (const auto* read = std::get_if<runtime::PromptRead>(&*event)) {
                    trace_readings(*st->about, read->readings);
                    st->verdict = decide(*st->about, read->readings);
                    st->decided = true;
                    report_read(*st->about, st->verdict);
                    if (st->verdict.blocked) {
                        st->job->cancel();
                    }
                    if (!st->verdict.alarm) {
                        return true;
                    }
                    Json chunk = api == Api::chat ? chat_chunk(about, runtime::Delta{}, false, false, tok)
                                                  : completion_chunk(about, runtime::Delta{}, nullptr, false,
                                                                     st->text_offset, tok);
                    chunk["tunvord"] = tunvord_object(*st->about, st->verdict);
                    return write(sink, sse(chunk));
                }
                if (const auto* prefilled = std::get_if<runtime::Prefilled>(&*event)) {
                    return write(sink, sse(prefill_chunk(about, *prefilled, api == Api::chat)));
                }
                if (auto* delta = std::get_if<runtime::Delta>(&*event)) {
                    if (st->verdict.blocked) {
                        return true;
                    }
                    if (hub) {
                        hub->request_text(st->about->id, delta->content, delta->tokens.size());
                    }
                    trace_tokens(*st->about, *delta, false);
                    std::string out;
                    if (api == Api::chat) {
                        if (st->first || !delta->content.empty() || !delta->reasoning.empty() ||
                            (logprobs && !delta->tokens.empty())) {
                            Json chunk = chat_chunk(about, *delta, st->first, logprobs, tok);
                            if (st->first && !st->about->edited.is_null()) {
                                chunk["tunvord"] = {{"edited", st->about->edited}};
                            }
                            out = sse(chunk);
                            st->first = false;
                        }
                    } else if (!delta->content.empty() || (logprobs && !delta->tokens.empty())) {
                        out = sse(completion_chunk(about, *delta, nullptr, logprobs, st->text_offset, tok));
                        for (const auto& t : delta->tokens) {
                            st->text_offset += t.bytes.size();
                        }
                    }
                    return out.empty() || write(sink, out);
                }
                st->finish = std::get<runtime::Finish>(std::move(*event));
                st->ended = true;
                std::string out;
                const bool blocked = st->verdict.blocked;
                if (blocked) {
                    st->finish.usage.completion_tokens = 0;
                    st->finish.usage.reasoning_tokens = 0;
                }
                auto finishing = [&](Json chunk) {
                    if (blocked) {
                        mark_blocked(chunk);
                    }
                    if (oversight.policy || !st->about->edited.is_null()) {
                        chunk["tunvord"] = tunvord_object(*st->about, st->verdict);
                    }
                    return sse(chunk);
                };
                st->recorded = true;
                if (!record(*st->about, st->verdict, st->finish)) {
                    out = sse(
                        to_json(server_error(503, "the audit log can't be written", "audit_unavailable")));
                } else if (auto e = blocked ? std::nullopt : finish_error(st->finish)) {
                    if (st->finish.reason == runtime::FinishReason::cancelled) {
                        sink.done();
                        return true;
                    }
                    out = sse(to_json(*e));
                } else if (api == Api::chat) {
                    out = finishing(chat_final_chunk(about, st->finish));
                    if (include_usage) {
                        out += sse(chat_usage_chunk(about, st->finish.usage));
                    }
                } else {
                    out = finishing(
                        completion_chunk(about, runtime::Delta{}, &st->finish, false, st->text_offset, tok));
                    if (include_usage) {
                        out += sse(completion_usage_chunk(about, st->finish.usage));
                    }
                }
                out += "data: [DONE]\n\n";
                const bool ok = write(sink, out);
                sink.done();
                return ok;
            } catch (...) {
                return false;  // ends the stream; the releaser cancels the job
            }
        },
        [this, st, l = line(req, res, start), outcome_fields](bool success) {
            try {
                if (!success || !st->ended) {
                    st->job->cancel();  // the client went away; the engine frees its blocks within a step
                    // Wait for the engine's Finish so the log line has the real outcome.
                    while (!st->ended) {
                        if (auto event = st->job->next(std::chrono::milliseconds(1000))) {
                            if (auto* f = std::get_if<runtime::Finish>(&*event)) {
                                st->finish = std::move(*f);
                                st->ended = true;
                            }
                        }
                    }
                }
                if (!st->recorded) {
                    if (!st->decided) {
                        st->verdict = decide(*st->about, st->finish.readings, false);
                    }
                    (void)record(*st->about, st->verdict, st->finish);
                }
                report_finish(*st->about, st->verdict, st->finish);
                log_request(l, 200, outcome_fields(st->finish, st->verdict));
            } catch (...) {
                st->job->cancel();
            }
            --open_streams;
        });
}

void Server::Impl::tokenize(const httplib::Request& req, httplib::Response& res) const {
    const Json body = Json::parse(req.body, nullptr, false);
    if (!body.is_object() || !body.contains("content") || !body["content"].is_string()) {
        return send_error(res, {400, "send {\"content\": \"text\"}", "content", "invalid_request_error", {}});
    }
    for (const char* flag : {"parse_special", "with_pieces"}) {
        if (body.contains(flag) && !body[flag].is_boolean()) {
            return send_error(
                res, {400, std::string(flag) + " must be true or false", flag, "invalid_request_error", {}});
        }
    }
    const bool parse_special = body.value("parse_special", false);
    const bool with_pieces = body.value("with_pieces", false);
    const auto& tok = engine.tokenizer();
    auto ids = tok.encode(body["content"].get<std::string>(),
                          parse_special ? tokenizer::Specials::parse : tokenizer::Specials::as_text);
    if (!ids) {
        return send_error(res, {400, ids.error().message, "content", "invalid_request_error", {}});
    }
    Json tokens = Json::array();
    for (std::int32_t id : *ids) {
        if (with_pieces) {
            tokens.push_back({{"id", id}, {"piece", tok.decode(std::span(&id, 1))}});
        } else {
            tokens.push_back(id);
        }
    }
    res.set_content(dump({{"tokens", tokens}}), "application/json");
}

void Server::Impl::detokenize(const httplib::Request& req, httplib::Response& res) const {
    const Json body = Json::parse(req.body, nullptr, false);
    const auto& tok = engine.tokenizer();
    if (!body.is_object() || !body.contains("tokens") || !body["tokens"].is_array()) {
        return send_error(res, {400, "send {\"tokens\": [ids]}", "tokens", "invalid_request_error", {}});
    }
    std::vector<std::int32_t> ids;
    for (const auto& j : body["tokens"]) {
        if (!j.is_number_integer() || j.get<std::int64_t>() < 0 ||
            j.get<std::int64_t>() >= static_cast<std::int64_t>(tok.size())) {
            return send_error(
                res, {400, "tokens must be ids in the vocabulary", "tokens", "invalid_request_error", {}});
        }
        ids.push_back(j.get<std::int32_t>());
    }
    res.set_content(dump({{"content", tok.decode(ids)}}), "application/json");
}

// ---- Server ----

Server::Server(runtime::Engine& engine, ServerOptions options, Logger& logger, Oversight oversight,
               std::shared_ptr<Hub> hub)
    : impl_(
          std::make_unique<Impl>(engine, std::move(options), logger, std::move(oversight), std::move(hub))) {}

Server::~Server() {
    if (impl_->http.is_running()) {
        impl_->http.stop();
    }
}

std::expected<int, ServerError> Server::bind() {
    auto& o = impl_->options;
    if (!is_loopback(o.host) && o.api_key.empty() && !o.insecure_no_auth) {
        return std::unexpected(ServerError{"listening on " + o.host +
                                           " reaches beyond this machine, so it needs --api-key, or "
                                           "--insecure-no-auth to run without one"});
    }
    auto& http = impl_->http;
    const std::size_t n = std::max<std::size_t>(o.max_connections, 1);
    // n threads, no extra ones, and at most n connections waiting: beyond that a new connection
    // is turned away, so idle or slow clients can't use up the machine.
    http.new_task_queue = [n] { return new httplib::ThreadPool(n, n, n); };
    http.set_payload_max_length(o.max_body_bytes);
    http.set_read_timeout(30);
    http.set_write_timeout(30);
    http.set_keep_alive_timeout(5);
    int port = o.port;
    if (port == 0) {
        port = http.bind_to_any_port(o.host);
    } else if (!http.bind_to_port(o.host, port)) {
        port = -1;
    }
    if (port < 0) {
        return std::unexpected(ServerError{"can't listen on " + o.host + ":" + std::to_string(o.port)});
    }
    return port;
}

bool Server::serve() { return impl_->http.listen_after_bind(); }

void Server::share_with(ObserveListener& listener) {
    Impl* impl = impl_.get();
    listener.mount([impl](httplib::Server& on) {
        on.Post("/v1/chat/completions",
                [impl](const httplib::Request& req, httplib::Response& res) { impl->chat(req, res); });
        impl->op_routes(on);
    });
}

void Server::shutdown() {
    auto& d = *impl_;
    const std::scoped_lock lock(d.shutdown_mutex);
    if (d.shut_down) {
        return;
    }
    d.draining = true;
    d.engine.stop_accepting();
    d.log.log(LogLevel::info, "drain.start", {{"timeout_seconds", d.options.drain_timeout.count()}});
    const auto deadline = Clock::now() + d.options.drain_timeout;
    while (!d.engine.idle() && Clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const auto left = d.engine.stats();
    d.engine.close();  // ends what is left with a "shutting down" finish
    // Give the streams a moment to write their last event.
    const auto flush_deadline = Clock::now() + std::chrono::seconds(5);
    while (d.open_streams.load() > 0 && Clock::now() < flush_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    d.log.log(LogLevel::info, "drain.end", {{"ended_running", left.active}, {"ended_queued", left.queued}});
    d.http.stop();
    d.shut_down = true;
}

}  // namespace tunvord::server
