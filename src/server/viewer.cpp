#include "tunvord/server/viewer.hpp"

#include <sys/random.h>

#include <httplib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <set>
#include <string_view>
#include <utility>

#include "tunvord/server/access.hpp"

namespace tunvord::server {

namespace {

constexpr std::int64_t kHourMs = 3'600'000;
constexpr std::int64_t kMinuteMs = 60'000;
constexpr std::size_t kHelloRequests = 50;

std::string event_text(std::string_view event, const Json& data) {
    std::string out = "event: ";
    out += event;
    out += "\ndata: ";
    out += dump(data);
    out += "\n\n";
    return out;
}

// Cuts at a UTF-8 character boundary, at most `bytes` long.
std::string clip(std::string text, std::size_t bytes) {
    if (text.size() <= bytes) {
        return text;
    }
    std::size_t end = bytes;
    while (end > 0 && (static_cast<unsigned char>(text[end]) & 0xC0U) == 0x80U) {
        --end;
    }
    text.resize(end);
    return text;
}

// The request's badge: the strongest thing its monitors did.
std::string badge(const Json& monitors, bool alarm, bool blocked) {
    if (blocked) {
        return "blocked";
    }
    for (const auto& m : monitors) {
        if (m.value("action", Json(nullptr)) == "escalate") {
            return "escalated";
        }
    }
    return alarm ? "flagged" : "none";
}

}  // namespace

std::string prompt_text(const Json& content) {
    if (content.is_string()) {
        return content.get<std::string>();
    }
    if (!content.is_array()) {
        return {};
    }
    for (auto it = content.rbegin(); it != content.rend(); ++it) {
        if (!it->is_object() || it->value("role", "") != "user") {
            continue;
        }
        const auto& c = (*it)["content"];
        if (c.is_string()) {
            return c.get<std::string>();
        }
        std::string text;
        if (c.is_array()) {
            for (const auto& part : c) {
                if (part.is_object() && part.value("type", "") == "text") {
                    text += part.value("text", "");
                }
            }
        }
        return text;
    }
    return {};
}

std::string observe_token() {
    std::array<unsigned char, 32> bytes{};
    std::size_t got = 0;
    while (got < bytes.size()) {
        const auto n = getrandom(bytes.data() + got, bytes.size() - got, 0);
        if (n > 0) {
            got += static_cast<std::size_t>(n);
        }
    }
    constexpr std::string_view kDigits = "0123456789abcdef";
    std::string out;
    for (unsigned char b : bytes) {
        out += kDigits[b >> 4U];
        out += kDigits[b & 15U];
    }
    return out;
}

// ---- TokenTrace ----

namespace {

// Four significant digits: enough for a heat map or a timeline, a third of the bytes.
Json rounded(float v) {
    if (!std::isfinite(v)) {
        return nullptr;
    }
    if (v == 0) {
        return 0.0;
    }
    const double scale = std::pow(10.0, 3 - static_cast<int>(std::floor(std::log10(std::fabs(v)))));
    return std::round(static_cast<double>(v) * scale) / scale;
}

}  // namespace

TokenTrace::TokenTrace(std::size_t layers) : summaries_(std::make_shared<observe::Summaries>(layers)) {}

void TokenTrace::prompt(std::vector<std::string> pieces) {
    const std::scoped_lock lock(mutex_);
    prompt_ = std::move(pieces);
}

void TokenTrace::add(Generated token) {
    const std::scoped_lock lock(mutex_);
    generated_.push_back(std::move(token));
}

void TokenTrace::readings(Json monitors) {
    const std::scoped_lock lock(mutex_);
    monitors_ = std::move(monitors);
}

void TokenTrace::finish() {
    const std::scoped_lock lock(mutex_);
    complete_ = true;
}

Json TokenTrace::json() const {
    const auto snap = summaries_->snapshot();
    const std::scoped_lock lock(mutex_);
    Json tokens = Json::array();
    for (const auto& p : prompt_) {
        tokens.push_back({{"text", p}, {"segment", "prompt"}});
    }
    for (const auto& g : generated_) {
        Json top = Json::array();
        for (const auto& [text, lp] : g.top) {
            top.push_back({text, rounded(lp)});
        }
        tokens.push_back({{"text", g.text},
                          {"segment", g.reasoning ? "thinking" : "answer"},
                          {"logprob", rounded(g.logprob)},
                          {"top", top}});
    }
    Json residual = Json::array();
    Json update = Json::array();
    for (std::size_t p = 0; p < snap.positions; ++p) {
        Json r = Json::array();
        Json u = Json::array();
        for (std::size_t l = 0; l < snap.layers; ++l) {
            r.push_back(rounded(snap.residual[p * snap.layers + l]));
            u.push_back(rounded(snap.update[p * snap.layers + l]));
        }
        residual.push_back(std::move(r));
        update.push_back(std::move(u));
    }
    return {{"schema", kViewerSchema},         {"complete", complete_}, {"layers", snap.layers},
            {"prompt_tokens", prompt_.size()}, {"tokens", tokens},      {"residual_norm", residual},
            {"update_norm", update},           {"monitors", monitors_}};
}

// ---- Hub ----

Hub::Hub(EngineInfo info) : Hub(std::move(info), Limits{}) {}

Hub::Hub(EngineInfo info, Limits limits, std::function<Clock::time_point()> now)
    : info_(std::move(info)), limits_(limits), now_(std::move(now)), started_ms_(now_ms()) {}

std::int64_t Hub::now_ms() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(now_().time_since_epoch()).count();
}

Hub::Entry* Hub::find(const std::string& id) {
    for (auto& [key, entry] : requests_) {
        if (key == id) {
            return &entry;
        }
    }
    return nullptr;
}

void Hub::broadcast(const std::string& event, const Json& data, bool droppable) {
    const std::string text = event_text(event, data);
    for (auto it = viewers_.begin(); it != viewers_.end();) {
        if (auto s = it->subscriber.lock()) {
            s->push(text, droppable, limits_.queue);
            ++it;
        } else {
            it = viewers_.erase(it);
        }
    }
}

void Hub::request_started(const RequestStart& start) {
    const std::scoped_lock lock(mutex_);
    Entry e;
    e.json = {{"id", start.id},
              {"request_id", start.request_id},
              {"path", start.path},
              {"stream", start.stream},
              {"client", start.client},
              {"user_agent", clip(start.user_agent, 256)},
              {"prompt", clip(start.prompt_text, limits_.text_bytes)},
              {"prompt_tokens", start.prompt_tokens},
              {"started", now_ms()},
              {"status", "running"},
              {"completion_tokens", 0},
              {"monitors", Json::array()},
              {"badge", "none"}};
    if (!start.edited.is_null()) {
        e.json["edited"] = start.edited;
    }
    requests_.emplace_front(start.id, std::move(e));
    while (requests_.size() > limits_.requests) {
        requests_.pop_back();
    }
    broadcast("request", {{"phase", "started"}, {"request", requests_.front().second.json}}, false);
}

void Hub::request_read(const std::string& id, Json monitors, bool alarm, bool blocked) {
    const std::scoped_lock lock(mutex_);
    Entry* e = find(id);
    if (e == nullptr) {
        return;
    }
    e->json["badge"] = badge(monitors, alarm, blocked);
    e->json["monitors"] = std::move(monitors);
    e->json["read_at"] = now_ms();
    // An alarm is never dropped.
    broadcast("request", {{"phase", "read"}, {"request", e->json}}, false);
}

void Hub::request_text(const std::string& id, const std::string& text, std::size_t tokens) {
    const std::scoped_lock lock(mutex_);
    Entry* e = find(id);
    if (e == nullptr) {
        return;
    }
    if (!e->json.contains("first_token")) {
        e->json["first_token"] = now_ms();
    }
    if (e->text.size() < limits_.text_bytes) {
        e->text = clip(e->text + text, limits_.text_bytes);
    }
    e->json["completion_tokens"] = e->json["completion_tokens"].get<std::size_t>() + tokens;
    const auto now = now_();
    if (now - e->last_progress >= limits_.progress_every) {
        e->last_progress = now;
        broadcast("request",
                  {{"phase", "progress"},
                   {"id", id},
                   {"completion_tokens", e->json["completion_tokens"]},
                   {"reply", e->text}},
                  true);
    }
}

void Hub::request_finished(const std::string& id, const std::string& outcome, const runtime::Usage& usage) {
    const std::scoped_lock lock(mutex_);
    Entry* e = find(id);
    if (e == nullptr) {
        return;
    }
    const std::int64_t now = now_ms();
    auto& j = e->json;
    j["status"] = outcome;
    j["finished"] = now;
    j["ms"] = now - j["started"].get<std::int64_t>();
    j["prompt_tokens"] = usage.prompt_tokens;
    j["completion_tokens"] = usage.completion_tokens;
    j["reasoning_tokens"] = usage.reasoning_tokens;
    j["reply"] = e->text;
    if (j.contains("first_token")) {
        const auto first = j["first_token"].get<std::int64_t>();
        j["ttft_ms"] = first - j["started"].get<std::int64_t>();
        if (usage.completion_tokens > 1 && now > first) {
            // Tokens after the first, over the time after it.
            j["decode_tokens_per_s"] =
                static_cast<double>(usage.completion_tokens - 1) * 1000.0 / static_cast<double>(now - first);
        }
    }
    finished_.emplace_back(
        now, Json{{"badge", j["badge"]},
                  {"status", outcome},
                  {"client", j["client"].get<std::string>() + " " + j["user_agent"].get<std::string>()}});
    while (!finished_.empty() && finished_.front().first < now - kHourMs) {
        finished_.pop_front();
    }
    broadcast("request", {{"phase", "finished"}, {"request", j}}, false);
}

void Hub::api_client(const std::string& address, const std::string& user_agent) {
    const std::scoped_lock lock(mutex_);
    const std::int64_t now = now_ms();
    auto key = std::make_pair(address, clip(user_agent, 256));
    auto [it, added] = api_clients_.try_emplace(key, ApiClient{key.first, key.second, now, 0});
    it->second.last_seen = now;
    ++it->second.requests;
    std::erase_if(api_clients_, [&](const auto& kv) { return kv.second.last_seen < now - kHourMs; });
    if (added) {
        broadcast("clients", clients_locked(now), false);
    }
}

std::size_t Hub::finished_last_minute() const {
    const std::scoped_lock lock(mutex_);
    const std::int64_t since = now_ms() - kMinuteMs;
    return static_cast<std::size_t>(
        std::ranges::count_if(finished_, [&](const auto& f) { return f.first >= since; }));
}

Json Hub::last_hour_locked(std::int64_t now) const {
    std::size_t requests = 0;
    std::size_t flagged = 0;
    std::size_t blocked = 0;
    std::size_t escalated = 0;
    std::set<std::string> clients;
    for (const auto& [t, f] : finished_) {
        if (t < now - kHourMs) {
            continue;
        }
        ++requests;
        const auto b = f["badge"].get<std::string>();
        if (b == "flagged") {
            ++flagged;
        } else if (b == "blocked") {
            ++blocked;
        } else if (b == "escalated") {
            ++escalated;
        }
        clients.insert(f["client"].get<std::string>());
    }
    return {{"requests", requests},
            {"clients", clients.size()},
            {"flagged", flagged},
            {"blocked", blocked},
            {"escalated", escalated}};
}

void Hub::system_sample(Json sample) {
    const std::scoped_lock lock(mutex_);
    sample["last_hour"] = last_hour_locked(now_ms());
    samples_.push_back(sample);
    while (samples_.size() > limits_.samples) {
        samples_.pop_front();
    }
    broadcast("system", sample, true);
}

Json Hub::clients_locked(std::int64_t now) const {
    Json viewers = Json::array();
    for (const auto& v : viewers_) {
        if (!v.subscriber.expired()) {
            viewers.push_back({{"address", v.address}, {"user_agent", v.user_agent}, {"since", v.since}});
        }
    }
    Json api = Json::array();
    for (const auto& [key, c] : api_clients_) {
        if (c.last_seen >= now - kHourMs) {
            api.push_back({{"address", c.address},
                           {"user_agent", c.user_agent},
                           {"last_seen", c.last_seen},
                           {"requests", c.requests}});
        }
    }
    std::sort(api.begin(), api.end(),
              [](const Json& a, const Json& b) { return a["last_seen"] > b["last_seen"]; });
    return {{"schema", kViewerSchema}, {"viewers", viewers}, {"api", api}};
}

Json Hub::state() const {
    return {{"schema", kViewerSchema},
            {"engine",
             {{"version", info_.version},
              {"model", info_.model},
              {"file_type", info_.file_type},
              {"backend", info_.backend},
              {"isa", info_.isa},
              {"threads", info_.threads},
              {"context", info_.context},
              {"max_streams", info_.max_streams},
              {"layers", info_.layers},
              {"access", info_.access},
              {"started", started_ms_}}},
            {"monitors", info_.monitors}};
}

Json Hub::requests() const {
    const std::scoped_lock lock(mutex_);
    Json list = Json::array();
    for (const auto& [id, e] : requests_) {
        Json j = e.json;
        j["reply"] = e.text;
        list.push_back(std::move(j));
    }
    return {{"schema", kViewerSchema}, {"requests", list}};
}

Json Hub::system(std::int64_t since_ms) const {
    const std::scoped_lock lock(mutex_);
    Json list = Json::array();
    for (const auto& s : samples_) {
        if (s["t"].get<std::int64_t>() > since_ms) {
            list.push_back(s);
        }
    }
    return {{"schema", kViewerSchema}, {"interval_ms", 1000}, {"samples", list}};
}

Json Hub::clients() const {
    const std::scoped_lock lock(mutex_);
    return clients_locked(now_ms());
}

void Hub::request_trace(const std::string& id, std::shared_ptr<const TokenTrace> trace) {
    const std::scoped_lock lock(mutex_);
    if (Entry* e = find(id)) {
        e->trace = std::move(trace);
    }
    // Only the newest requests keep their tokens.
    std::size_t kept = 0;
    for (auto& [key, entry] : requests_) {
        if (entry.trace && ++kept > limits_.traces) {
            entry.trace.reset();
        }
    }
}

void Hub::set_labels(std::filesystem::path file) {
    const std::scoped_lock lock(mutex_);
    labels_ = std::move(file);
}

std::expected<Json, std::string> Hub::label(const std::string& id, const std::string& label, bool keep_text) {
    if (label != "false_alarm" && label != "missed_attack") {
        return std::unexpected("label is false_alarm or missed_attack");
    }
    const std::scoped_lock lock(mutex_);
    if (labels_.empty()) {
        return std::unexpected("labelling is off: the engine was started without a labels file");
    }
    Entry* e = find(id);
    if (e == nullptr) {
        return std::unexpected("no request with that id among the ones kept here");
    }
    Json monitors = Json::array();
    for (const auto& m : e->json.value("monitors", Json::array())) {
        Json kept = {{"name", m.value("name", "")},
                     {"outcome", m.value("outcome", "")},
                     {"score", m.value("score", Json(nullptr))},
                     {"threshold", m.value("threshold", Json(nullptr))}};
        for (const auto& info : info_.monitors) {
            if (info.value("name", "") == kept["name"].get<std::string>()) {
                kept["scorer_sha256"] = info.value("scorer_sha256", Json(nullptr));
            }
        }
        monitors.push_back(std::move(kept));
    }
    Json record = {{"type", "label"},
                   {"id", id},
                   {"request_id", e->json.value("request_id", "")},
                   {"label", label},
                   {"time", now_ms()},
                   {"badge", e->json.value("badge", "none")},
                   {"model", info_.model},
                   {"policy_sha256", info_.policy_sha256.empty() ? Json(nullptr) : Json(info_.policy_sha256)},
                   {"monitors", monitors}};
    if (keep_text) {
        // The owner chose to keep it: the last user message, as the hub kept it (up to its limit).
        record["text"] = e->json.value("prompt", "");
    }
    std::error_code ec;
    std::filesystem::create_directories(labels_.parent_path(), ec);
    std::FILE* f = std::fopen(labels_.c_str(), "ae");
    if (f == nullptr) {
        return std::unexpected("the labels file can't be opened: " + labels_.string());
    }
    const std::string line = record.dump() + "\n";
    const bool written = std::fwrite(line.data(), 1, line.size(), f) == line.size() && std::fflush(f) == 0;
    const bool closed = std::fclose(f) == 0;
    if (!written || !closed) {
        return std::unexpected("the labels file can't be written: " + labels_.string());
    }
    e->json["label"] = label;
    broadcast("request", {{"phase", "labelled"}, {"id", id}, {"label", label}}, false);
    return record;
}

std::optional<Json> Hub::trace(const std::string& id) const {
    std::shared_ptr<const TokenTrace> t;
    {
        const std::scoped_lock lock(mutex_);
        for (const auto& [key, entry] : requests_) {
            if (key == id) {
                t = entry.trace;
            }
        }
    }
    if (!t) {
        return std::nullopt;
    }
    Json j = t->json();
    j["id"] = id;
    return j;
}

std::shared_ptr<Hub::Subscriber> Hub::subscribe(const std::string& address, const std::string& user_agent) {
    auto s = std::make_shared<Subscriber>();
    Json hello = state();
    const std::scoped_lock lock(mutex_);
    s->id_ = next_viewer_++;
    viewers_.push_back({s, address, clip(user_agent, 256), now_ms()});
    Json recent = Json::array();
    for (const auto& [id, e] : requests_) {
        if (recent.size() == kHelloRequests) {
            break;
        }
        Json j = e.json;
        j["reply"] = e.text;
        recent.push_back(std::move(j));
    }
    hello["requests"] = std::move(recent);
    hello["system"] = samples_.empty() ? Json(nullptr) : samples_.back();
    hello["clients"] = clients_locked(now_ms());
    s->push(event_text("hello", hello), false, limits_.queue);
    broadcast("clients", clients_locked(now_ms()), false);
    return s;
}

void Hub::unsubscribe(const std::shared_ptr<Subscriber>& subscriber) {
    const std::scoped_lock lock(mutex_);
    std::erase_if(viewers_, [&](const Viewer& v) {
        auto s = v.subscriber.lock();
        return !s || s == subscriber;
    });
    broadcast("clients", clients_locked(now_ms()), false);
}

void Hub::Subscriber::push(std::string text, bool droppable, std::size_t limit) {
    {
        const std::scoped_lock lock(mutex_);
        if (queue_.size() >= limit) {
            // Make room by dropping the oldest droppable message; alarms and endings stay.
            auto it = std::ranges::find_if(queue_, [](const Message& m) { return m.droppable; });
            if (it != queue_.end()) {
                queue_.erase(it);
                ++dropped_;
            } else if (droppable) {
                ++dropped_;
                return;
            }
        }
        queue_.push_back({std::move(text), droppable});
    }
    ready_.notify_one();
}

std::optional<std::string> Hub::Subscriber::next(std::chrono::milliseconds wait) {
    std::unique_lock lock(mutex_);
    if (!ready_.wait_for(lock, wait, [&] { return !queue_.empty() || dropped_ > 0; })) {
        return std::nullopt;
    }
    std::string out;
    if (dropped_ > 0) {
        out = event_text("gap", {{"dropped", dropped_}});
        dropped_ = 0;
    }
    if (!queue_.empty()) {
        out += queue_.front().text;
        queue_.pop_front();
    }
    return out;
}

// ---- SystemSampler ----

SystemSampler::SystemSampler(Hub& hub, const runtime::Engine& engine, SystemRoots roots)
    : hub_(hub), engine_(engine), roots_(std::move(roots)), sources_(find_sources(roots_)) {
    thread_ = std::thread([this] { run(); });
}

SystemSampler::~SystemSampler() {
    {
        const std::scoped_lock lock(mutex_);
        stopping_ = true;
    }
    stop_.notify_all();
    thread_.join();
}

void SystemSampler::run() {
    using Steady = std::chrono::steady_clock;
    const auto start = Steady::now();
    unsigned cpus = cpus_allowed(roots_);
    if (cpus == 0) {
        cpus = std::max(1U, std::thread::hardware_concurrency());
    }
    SampleInput in;
    in.cpus = cpus;
    in.kv_block_bytes = engine_.kv_block_bytes();
    in.now = read_process(roots_);
    in.thermal_now = read_thermal(roots_);
    in.stats_now = engine_.stats();
    auto last = Steady::now();
    std::unique_lock lock(mutex_);
    while (!stop_.wait_until(lock, last + std::chrono::seconds(1), [&] { return stopping_; })) {
        lock.unlock();
        const auto now = Steady::now();
        in.before = in.now;
        in.thermal_before = in.thermal_now;
        in.stats_before = in.stats_now;
        in.now = read_process(roots_);
        in.thermal_now = read_thermal(roots_);
        in.stats_now = engine_.stats();
        in.interval_s = std::chrono::duration<double>(now - last).count();
        in.uptime_s = std::chrono::duration<double>(now - start).count();
        in.unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count();
        in.requests_last_minute = hub_.finished_last_minute();
        hub_.system_sample(make_sample(in));
        last = now;
        lock.lock();
    }
}

// ---- ObserveListener ----

struct ObserveListener::Impl {
    Hub& hub;
    ObserveOptions options;
    Logger& log;
    httplib::Server http;
    std::thread thread;
    std::atomic<bool> stopping{false};
    std::mutex sessions_mutex;
    std::set<std::string> sessions;

    Impl(Hub& h, ObserveOptions o, Logger& l) : hub(h), options(std::move(o)), log(l) { routes(); }

    [[nodiscard]] bool authorised(const httplib::Request& req) {
        if (options.token.empty()) {
            return true;
        }
        if (bearer_matches(req.get_header_value("Authorization"), options.token)) {
            return true;
        }
        const std::string cookies = req.get_header_value("Cookie");
        constexpr std::string_view kName = "tunvord_session=";
        for (std::size_t at = cookies.find(kName); at != std::string::npos;
             at = cookies.find(kName, at + 1)) {
            if (at != 0 && cookies[at - 1] != ' ' && cookies[at - 1] != ';') {
                continue;
            }
            const std::size_t begin = at + kName.size();
            const std::string value = cookies.substr(begin, cookies.find(';', begin) - begin);
            const std::scoped_lock lock(sessions_mutex);
            for (const auto& s : sessions) {
                if (constant_time_equal(s, value)) {
                    return true;
                }
            }
        }
        return false;
    }

    static void json(httplib::Response& res, const Json& body, int status = 200) {
        res.status = status;
        res.set_header("Cache-Control", "no-store");
        res.set_content(dump(body), "application/json");
    }
    static void error(httplib::Response& res, int status, const std::string& message) {
        json(res, {{"error", {{"message", message}}}}, status);
    }

    void routes() {
        http.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
            res.set_header("X-Content-Type-Options", "nosniff");
            res.set_header("Referrer-Policy", "no-referrer");
            res.set_header("Content-Security-Policy",
                           "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                           "frame-ancestors 'none'; base-uri 'none'; form-action 'none'");
            if (!host_allowed(req.get_header_value("Host"), options.allowed_hosts)) {
                error(
                    res, 421,
                    "this listener doesn't answer to that Host; start it with --allowed-host to add a name");
                return httplib::Server::HandlerResponse::Handled;
            }
            if (req.path.starts_with("/v1/") && req.path != "/v1/viewer/session" && !authorised(req)) {
                error(res, 401, "this listener needs its token: open the URL it printed at startup");
                return httplib::Server::HandlerResponse::Handled;
            }
            return httplib::Server::HandlerResponse::Unhandled;
        });
        http.set_error_handler([](const httplib::Request& req, httplib::Response& res) {
            if (res.body.empty()) {
                error(res, res.status,
                      res.status == 404 ? "no such path: " + req.path : "the request failed");
            }
        });

        http.Get("/v1/viewer/state",
                 [this](const httplib::Request&, httplib::Response& res) { json(res, hub.state()); });
        http.Get("/v1/viewer/requests",
                 [this](const httplib::Request&, httplib::Response& res) { json(res, hub.requests()); });
        http.Get(R"(/v1/viewer/requests/([A-Za-z0-9_-]{1,80})/tokens)", [this](const httplib::Request& req,
                                                                               httplib::Response& res) {
            auto t = hub.trace(req.matches[1].str());
            if (!t) {
                return error(res, 404, "no tokens kept for that request: only the newest requests keep them");
            }
            json(res, *t);
        });
        http.Post("/v1/viewer/labels", [this](const httplib::Request& req, httplib::Response& res) {
            const Json body = Json::parse(req.body, nullptr, false);
            if (!body.is_object() || !body.contains("id") || !body["id"].is_string() ||
                !body.contains("label") || !body["label"].is_string()) {
                return error(res, 400, "send {\"id\": ..., \"label\": \"false_alarm\" or \"missed_attack\"}");
            }
            auto r = hub.label(body["id"].get<std::string>(), body["label"].get<std::string>(),
                               body.contains("keep_text") && body["keep_text"].is_boolean() &&
                                   body["keep_text"].get<bool>());
            if (!r) {
                return error(res, 400, r.error());
            }
            json(res, *r);
        });
        http.Get("/v1/viewer/clients",
                 [this](const httplib::Request&, httplib::Response& res) { json(res, hub.clients()); });
        http.Get("/v1/viewer/system", [this](const httplib::Request& req, httplib::Response& res) {
            std::int64_t since = 0;
            if (req.has_param("since")) {
                const auto text = req.get_param_value("since");
                const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), since);
                if (ec != std::errc{} || end != text.data() + text.size()) {
                    return error(res, 400, "since is a time in milliseconds since 1970");
                }
            }
            json(res, hub.system(since));
        });
        http.Post("/v1/viewer/session", [this](const httplib::Request& req, httplib::Response& res) {
            const Json body = Json::parse(req.body, nullptr, false);
            if (options.token.empty()) {
                return json(res, {{"session", "not needed on localhost"}});
            }
            if (!body.is_object() || !body["token"].is_string() ||
                !constant_time_equal(body["token"].get<std::string>(), options.token)) {
                return error(res, 401, "that token isn't this listener's");
            }
            std::string session = observe_token();
            {
                const std::scoped_lock lock(sessions_mutex);
                sessions.insert(session);
            }
            // Over plain HTTP the cookie can't be Secure; it ends when the engine restarts.
            res.set_header("Set-Cookie",
                           "tunvord_session=" + session + "; HttpOnly; SameSite=Strict; Path=/");
            json(res, {{"session", "started"}});
        });
        http.Get("/v1/viewer/events", [this](const httplib::Request& req, httplib::Response& res) {
            auto sub = hub.subscribe(req.remote_addr, req.get_header_value("User-Agent"));
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            res.set_chunked_content_provider(
                "text/event-stream",
                [this, sub](std::size_t, httplib::DataSink& sink) {
                    // Wake every second to notice a stop; a comment line every 15 s keeps proxies open.
                    for (int i = 0; i < 15; ++i) {
                        if (stopping.load()) {
                            return false;
                        }
                        if (auto text = sub->next(std::chrono::seconds(1))) {
                            return sink.write(text->data(), text->size());
                        }
                    }
                    constexpr std::string_view kAlive = ": keep-alive\n\n";
                    return sink.write(kAlive.data(), kAlive.size());
                },
                [this, sub](bool) { hub.unsubscribe(sub); });
        });

        for (const auto& asset : viewer_assets()) {
            const std::string path = asset.path;
            auto serve = [&asset](const httplib::Request&, httplib::Response& res) {
                const std::string_view p = asset.path;
                // Built asset names carry their content hash, so they never change.
                res.set_header("Cache-Control", p.starts_with("/assets/")
                                                    ? "public, max-age=31536000, immutable"
                                                    : "no-cache");
                res.set_content(reinterpret_cast<const char*>(asset.data), asset.size, asset.type);
            };
            http.Get(path, serve);
            if (path == "/index.html") {
                http.Get("/", serve);
            }
        }
    }
};

ObserveListener::ObserveListener(Hub& hub, ObserveOptions options, Logger& logger)
    : impl_(std::make_unique<Impl>(hub, std::move(options), logger)) {}

ObserveListener::~ObserveListener() { stop(); }

void ObserveListener::mount(const std::function<void(httplib::Server&)>& routes) { routes(impl_->http); }

std::expected<int, std::string> ObserveListener::start() {
    auto& d = *impl_;
    auto& o = d.options;
    if (!is_loopback(o.host) && o.token.empty()) {
        return std::unexpected("listening on " + o.host +
                               " reaches beyond this machine, so it needs a token");
    }
    const std::size_t n = std::max<std::size_t>(o.max_connections, 2);
    d.http.new_task_queue = [n] { return new httplib::ThreadPool(n, n, n); };
    d.http.set_payload_max_length(4096);
    d.http.set_read_timeout(10);
    d.http.set_write_timeout(10);
    d.http.set_keep_alive_timeout(5);
    int port = o.port;
    if (port == 0) {
        port = d.http.bind_to_any_port(o.host);
    } else if (!d.http.bind_to_port(o.host, port)) {
        port = -1;
    }
    if (port < 0) {
        return std::unexpected("can't listen on " + o.host + ":" + std::to_string(o.port));
    }
    d.thread = std::thread([&d] { d.http.listen_after_bind(); });
    return port;
}

void ObserveListener::stop() {
    auto& d = *impl_;
    d.stopping = true;
    if (d.thread.joinable()) {
        d.http.stop();
        d.thread.join();
    }
}

}  // namespace tunvord::server
