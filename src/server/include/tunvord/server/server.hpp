#pragma once

#include <chrono>
#include <cstddef>
#include <expected>
#include <memory>
#include <string>
#include <vector>

#include "tunvord/monitor/policy.hpp"
#include "tunvord/runtime/engine.hpp"
#include "tunvord/server/api.hpp"
#include "tunvord/server/audit.hpp"
#include "tunvord/server/log.hpp"
#include "tunvord/server/viewer.hpp"

// The OpenAI-compatible HTTP server.
//
//   POST /v1/chat/completions   chat, streamed over SSE or whole
//   POST /v1/completions        plain text completion, the same way
//   GET  /v1/models             the one model served, with the server's limits
//   POST /tokenize, /detokenize text to token ids and back
//   GET  /health                200 while serving, 503 while shutting down
//
// One thread per connection, with the total number of connections capped. A handler turns the
// request into an engine Request, submits it, and reads the job's events: a stream writes each
// one as it arrives (with a comment line every 15 s so proxies keep the connection open), and a
// whole reply waits for the end. A client that goes away cancels its job.
//
// With a monitor policy, each request's monitors decide once its prompt is in, before any of the
// reply is sent. Flagged results go in the reply's `tunvord` object. A blocked reply ends with
// finish_reason "content_filter" and no text. While a judge is asked, the reply is generated and
// held, so a request the judge allows loses no more time than the judge takes.
namespace tunvord::server {

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 8080;  // 0 picks a free port
    std::string api_key;
    bool insecure_no_auth = false;
    std::vector<std::string> allowed_hosts;
    std::string model_alias;  // the model's id in the API; the engine's name if empty
    bool default_thinking = false;
    ReasoningField reasoning_field = ReasoningField::reasoning_content;
    std::size_t max_connections = 32;  // connection threads; as many more may wait to be served
    std::chrono::seconds drain_timeout{30};
    std::chrono::milliseconds heartbeat{15'000};
    std::size_t max_body_bytes = std::size_t{16} << 20U;
    std::string concept_cache;  // where built concepts are kept per model file; empty: memory only
    std::string model_file;     // the served file, hashed for the concept cache if the engine hasn't
};

// The monitors' actions and the audit log. Without a policy no monitor acts; without a log nothing
// is recorded.
struct Oversight {
    std::shared_ptr<const monitor::Policy> policy;  // its probes are the engine's, in the same order
    std::string judge_api_key;
    std::shared_ptr<AuditLog> audit;
    AuditText audit_text = AuditText::cause;
    Json about = Json::object();  // what every record says: the build, the model's hash, the ISA
};

struct ServerError {
    std::string message;
};

class Server {
  public:
    // With a hub, every request and API client is reported to the viewer API.
    Server(runtime::Engine& engine, ServerOptions options, Logger& logger, Oversight oversight = {},
           std::shared_ptr<Hub> hub = nullptr);
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;
    Server(Server&&) = delete;
    Server& operator=(Server&&) = delete;
    ~Server();

    // Checks the options and binds the listening socket. Returns the port it bound.
    [[nodiscard]] std::expected<int, ServerError> bind();
    // Serves until shutdown() has finished. Returns false if the listener failed.
    bool serve();
    // Before the listener starts: it serves chat completions and the ops endpoints too, so the
    // viewer's Playground sends what any API client sends, behind the viewer's own token.
    void share_with(ObserveListener& listener);
    // The graceful drain: /health turns 503 and new requests get 503; running requests have up
    // to drain_timeout to finish; then the rest end with a "shutting down" error (an SSE error
    // event for streams, 503 otherwise) and the listener stops. Safe to call from any thread.
    void shutdown();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tunvord::server
