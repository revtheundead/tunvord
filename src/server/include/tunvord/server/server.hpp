#pragma once

#include <chrono>
#include <cstddef>
#include <expected>
#include <memory>
#include <string>
#include <vector>

#include "tunvord/runtime/engine.hpp"
#include "tunvord/server/api.hpp"
#include "tunvord/server/log.hpp"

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
};

struct ServerError {
    std::string message;
};

class Server {
  public:
    Server(runtime::Engine& engine, ServerOptions options, Logger& logger);
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;
    Server(Server&&) = delete;
    Server& operator=(Server&&) = delete;
    ~Server();

    // Checks the options and binds the listening socket. Returns the port it bound.
    [[nodiscard]] std::expected<int, ServerError> bind();
    // Serves until shutdown() has finished. Returns false if the listener failed.
    bool serve();
    // The graceful drain: /health turns 503 and new requests get 503; running requests have up
    // to drain_timeout to finish; then the rest end with a "shutting down" error (an SSE error
    // event for streams, 503 otherwise) and the listener stops. Safe to call from any thread.
    void shutdown();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tunvord::server
