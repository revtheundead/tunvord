#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "tunvord/runtime/engine.hpp"
#include "tunvord/server/api.hpp"
#include "tunvord/server/log.hpp"
#include "tunvord/server/system.hpp"

// The viewer API: what the engine is doing, for the web viewer and any other client.
//
// The Hub collects it. The API server tells it about each request (started, the monitors' reading,
// tokens, finished) and about each API client; the sampler gives it a system sample a second. It
// keeps the recent requests, a 15-minute ring of samples and the clients, and fans events out to
// each connected viewer through a bounded queue, serialised to text on the caller's thread: never
// on the engine's decode thread.
//
// A viewer that falls behind loses progress and system events, never alarms or a request's end,
// and is told how many it lost with a `gap` event. The engine never waits for a viewer.
//
// The ObserveListener serves the Hub over HTTP on its own port, with the viewer's files: SSE at
// /v1/viewer/events and JSON at /v1/viewer/{state,requests,system,clients}. See viewer/API.md.
namespace httplib {
class Server;
}  // namespace httplib

namespace tunvord::server {

inline constexpr const char* kViewerSchema = "1.2";

// What a viewer needs to know about the engine, sent in `hello` and /v1/viewer/state.
struct EngineInfo {
    std::string version;    // the engine's own version
    std::string model;      // the model's id in the API
    std::string file_type;  // quantisation, as the file names it
    std::string backend = "cpu";
    std::string isa;
    std::size_t threads = 0;
    std::size_t context = 0;
    std::size_t max_streams = 0;
    std::size_t layers = 0;
    // "local" when the listener is on loopback, "token" when other devices can reach it with the
    // token. The viewer warns that everyone holding the link sees every prompt.
    std::string access = "local";
    Json monitors = Json::array();  // name, action, calibrated
};

struct RequestStart {
    std::string id;          // the API's response id
    std::string request_id;  // the log's x-request-id
    std::string path;
    bool stream = false;
    std::string client;  // address
    std::string user_agent;
    std::string prompt_text;  // the last user message, or the completion prompt
    std::size_t prompt_tokens = 0;
    Json edited;  // the behaviour it runs with: sha256, name, ops; null if none
};

class Hub {
  public:
    using Clock = std::chrono::system_clock;
    // Each viewer's queue; the limits on what is kept.
    struct Limits {
        std::size_t queue = 256;
        std::size_t requests = 200;
        std::size_t samples = 900;  // 15 minutes, one a second
        std::size_t text_bytes = 8192;
        std::chrono::milliseconds progress_every{250};
    };

    explicit Hub(EngineInfo info);
    Hub(EngineInfo info, Limits limits, std::function<Clock::time_point()> now = Clock::now);

    // From the API server.
    void request_started(const RequestStart& start);
    // The monitors' reading: `monitors` as the API's `tunvord.monitors`, plus each one's cause text.
    void request_read(const std::string& id, Json monitors, bool alarm, bool blocked);
    void request_text(const std::string& id, const std::string& text, std::size_t tokens);
    void request_finished(const std::string& id, const std::string& outcome, const runtime::Usage& usage);
    void api_client(const std::string& address, const std::string& user_agent);

    // From the sampler.
    void system_sample(Json sample);
    // Requests that finished in the last minute, for requests_per_minute.
    [[nodiscard]] std::size_t finished_last_minute() const;

    // A connected viewer. Its queue starts with `hello`.
    class Subscriber {
      public:
        // The next message as SSE text, waiting up to `wait`; nothing if none came.
        [[nodiscard]] std::optional<std::string> next(std::chrono::milliseconds wait);

      private:
        friend class Hub;
        void push(std::string text, bool droppable, std::size_t limit);
        std::mutex mutex_;
        std::condition_variable ready_;
        struct Message {
            std::string text;
            bool droppable;
        };
        std::deque<Message> queue_;
        std::size_t dropped_ = 0;
        std::uint64_t id_ = 0;
    };
    [[nodiscard]] std::shared_ptr<Subscriber> subscribe(const std::string& address,
                                                        const std::string& user_agent);
    void unsubscribe(const std::shared_ptr<Subscriber>& subscriber);

    // The fetch endpoints' bodies.
    [[nodiscard]] Json state() const;
    [[nodiscard]] Json requests() const;
    [[nodiscard]] Json system(std::int64_t since_ms = 0) const;
    [[nodiscard]] Json clients() const;

  private:
    struct Entry {
        Json json;
        std::string text;  // the reply so far
        Clock::time_point last_progress{};
    };
    struct Viewer {
        std::weak_ptr<Subscriber> subscriber;
        std::string address, user_agent;
        std::int64_t since = 0;
    };
    struct ApiClient {
        std::string address, user_agent;
        std::int64_t last_seen = 0;
        std::uint64_t requests = 0;
    };

    [[nodiscard]] std::int64_t now_ms() const;
    [[nodiscard]] Json clients_locked(std::int64_t now) const;
    [[nodiscard]] Json last_hour_locked(std::int64_t now) const;
    void broadcast(const std::string& event, const Json& data, bool droppable);
    Entry* find(const std::string& id);

    EngineInfo info_;
    Limits limits_;
    std::function<Clock::time_point()> now_;
    std::int64_t started_ms_;
    mutable std::mutex mutex_;
    std::deque<std::pair<std::string, Entry>> requests_;
    std::deque<Json> samples_;
    std::deque<std::pair<std::int64_t, Json>> finished_;  // time and summary, for the last hour
    std::vector<Viewer> viewers_;
    std::map<std::pair<std::string, std::string>, ApiClient> api_clients_;
    std::uint64_t next_viewer_ = 1;
};

// Reads the process and the engine once a second into the Hub, on its own thread.
class SystemSampler {
  public:
    SystemSampler(Hub& hub, const runtime::Engine& engine, SystemRoots roots = {});
    SystemSampler(const SystemSampler&) = delete;
    SystemSampler& operator=(const SystemSampler&) = delete;
    SystemSampler(SystemSampler&&) = delete;
    SystemSampler& operator=(SystemSampler&&) = delete;
    ~SystemSampler();

    [[nodiscard]] const SystemSources& sources() const noexcept { return sources_; }

  private:
    void run();
    Hub& hub_;
    const runtime::Engine& engine_;
    SystemRoots roots_;
    SystemSources sources_;
    std::mutex mutex_;
    std::condition_variable stop_;
    bool stopping_ = false;
    std::thread thread_;
};

struct ObserveOptions {
    std::string host = "127.0.0.1";
    int port = 8081;  // 0 picks a free port
    std::vector<std::string> allowed_hosts;
    // Needed beyond localhost: the page trades it for a session cookie. Empty on localhost.
    std::string token;
    std::size_t max_connections = 16;
};

class ObserveListener {
  public:
    ObserveListener(Hub& hub, ObserveOptions options, Logger& logger);
    ObserveListener(const ObserveListener&) = delete;
    ObserveListener& operator=(const ObserveListener&) = delete;
    ObserveListener(ObserveListener&&) = delete;
    ObserveListener& operator=(ObserveListener&&) = delete;
    ~ObserveListener();

    // Adds routes to the listener (the API server's, through Server::share_with). Only before
    // start(). They sit behind the listener's own Host check and token.
    void mount(const std::function<void(httplib::Server&)>& routes);
    // Binds and starts serving on its own thread. Returns the port it bound.
    [[nodiscard]] std::expected<int, std::string> start();
    void stop();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The viewer's built files, embedded at build time: path ("/index.html", "/assets/...") to bytes.
struct ViewerAsset {
    const char* path;
    const char* type;
    const unsigned char* data;
    std::size_t size;
};
[[nodiscard]] std::span<const ViewerAsset> viewer_assets();

// A random token for the observe listener beyond localhost.
[[nodiscard]] std::string observe_token();

// The text to show from a request: the last user message of a chat, or a completion's prompt.
[[nodiscard]] std::string prompt_text(const Json& content);

}  // namespace tunvord::server
