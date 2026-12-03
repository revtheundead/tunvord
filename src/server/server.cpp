#include "tunvord/server/server.hpp"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <mutex>
#include <random>
#include <thread>
#include <utility>

#include "tunvord/chat/template.hpp"
#include "tunvord/model/prompt.hpp"
#include "tunvord/server/access.hpp"

namespace tunvord::server {

namespace {

using Clock = std::chrono::steady_clock;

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
    httplib::Server http;
    std::string model_id;
    std::int64_t started = unix_now();
    std::atomic<bool> draining{false};
    std::atomic<std::size_t> open_streams{0};
    std::mutex shutdown_mutex;
    bool shut_down = false;

    Impl(runtime::Engine& e, ServerOptions o, Logger& l)
        : engine(e),
          options(std::move(o)),
          log(l),
          model_id(options.model_alias.empty() ? e.name() : options.model_alias) {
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
    void generate(const httplib::Request& req, httplib::Response& res, Clock::time_point start, Api api,
                  runtime::Request request, const Common& common);
};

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
    inputs.set("add_generation_prompt", true);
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
    request.split_thinking = true;
    request.enable_thinking = parsed->enable_thinking;
    request.thinking_budget = parsed->thinking_budget;
    generate(req, res, start, Api::chat, std::move(request), parsed->common);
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
        request.prompt = std::move(parsed->prompt_ids);
    }
    request.sampling = parsed->common.sampling;
    request.max_tokens = parsed->common.max_tokens.value_or(0);
    request.stop = parsed->common.stop;
    request.top_logprobs = parsed->common.top_logprobs;
    generate(req, res, start, Api::completion, std::move(request), parsed->common);
}

void Server::Impl::generate(const httplib::Request& req, httplib::Response& res, Clock::time_point start,
                            Api api, runtime::Request request, const Common& common) {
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
    if (!common.ignored.empty()) {
        res.set_header("x-tunvord-ignored", join(common.ignored));
    }
    const auto& tok = engine.tokenizer();

    auto outcome_fields = [](const runtime::Finish& f) -> LogFields {
        return {{"finish", std::string(runtime::to_string(f.reason))},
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
        for (;;) {
            auto event = job->next(std::chrono::milliseconds(200));
            if (!event) {
                if (req.is_connection_closed()) {
                    job->cancel();
                }
                continue;
            }
            if (auto* delta = std::get_if<runtime::Delta>(&*event)) {
                reply.add(*delta);
                continue;
            }
            finish = std::get<runtime::Finish>(std::move(*event));
            break;
        }
        if (auto e = finish_error(finish)) {
            send_error(res, *e);
        } else {
            const Json out = api == Api::chat
                                 ? chat_response(info, reply, finish, common.logprobs, tok)
                                 : completion_response(info, reply, finish, common.logprobs, tok);
            res.set_content(dump(out), "application/json");
        }
        log_request(req, res, start, outcome_fields(finish));
        return;
    }

    // A stream: each event becomes one SSE message as soon as it arrives.
    struct Stream {
        std::shared_ptr<runtime::Job> job;
        bool first = true;
        bool ended = false;
        std::size_t text_offset = 0;
        runtime::Finish finish;
        ResponseInfo info;
    };
    auto st = std::make_shared<Stream>();
    st->job = job;
    st->info = info;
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
                if (auto* delta = std::get_if<runtime::Delta>(&*event)) {
                    std::string out;
                    if (api == Api::chat) {
                        if (st->first || !delta->content.empty() || !delta->reasoning.empty() ||
                            (logprobs && !delta->tokens.empty())) {
                            out = sse(chat_chunk(about, *delta, st->first, logprobs, tok));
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
                if (auto e = finish_error(st->finish)) {
                    if (st->finish.reason == runtime::FinishReason::cancelled) {
                        sink.done();
                        return true;
                    }
                    out = sse(to_json(*e));
                } else if (api == Api::chat) {
                    out = sse(chat_final_chunk(about, st->finish));
                    if (include_usage) {
                        out += sse(chat_usage_chunk(about, st->finish.usage));
                    }
                } else {
                    out = sse(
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
                log_request(l, 200, outcome_fields(st->finish));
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

Server::Server(runtime::Engine& engine, ServerOptions options, Logger& logger)
    : impl_(std::make_unique<Impl>(engine, std::move(options), logger)) {}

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
