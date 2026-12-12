#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "tunvord/chat/template.hpp"
#include "tunvord/gguf/gguf.hpp"
#include "tunvord/intervene/intervene.hpp"
#include "tunvord/model/kv_cache.hpp"
#include "tunvord/model/model.hpp"
#include "tunvord/monitor/probe.hpp"
#include "tunvord/observe/observe.hpp"
#include "tunvord/runtime/sampler.hpp"
#include "tunvord/tokenizer/tokenizer.hpp"

// The engine: one model, one KV cache and one worker thread that runs every request.
//
// A caller submits a Request and gets a Job back: the request's channel. The worker takes jobs
// from a bounded queue, up to max_streams at once, and goes round them one step at a time: a
// step is a chunk of the prompt, or one generated token. So a long prompt doesn't stall the
// other streams, and a cancelled job (a client that went away) stops within one step and gives
// its KV blocks back. Each step's text goes into the job's channel, which the caller reads at
// its own pace; a slow reader never holds up the worker.
//
// Each request's KV blocks are taken when it starts, for its prompt plus its max_tokens, so a
// running request can never find the cache full. A request that doesn't fit waits in the queue.
namespace tunvord::runtime {

enum class FinishReason : std::uint8_t {
    stop,       // an end-of-turn token or a stop string
    length,     // max_tokens reached
    cancelled,  // the caller cancelled (the client disconnected)
    timeout,    // the request ran past the request timeout
    shutdown,   // the server is shutting down
    error,      // see Finish::message
};

struct GeneratedToken {
    std::int32_t token = 0;
    std::string bytes;  // the token's bytes, which may be part of a UTF-8 character
    float logprob = 0;
    std::vector<TokenLogprob> top;
    bool reasoning = false;  // part of the thinking block
};

// Text that can be sent now, and the tokens generated since the last Delta.
struct Delta {
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToken> tokens;
};

struct Usage {
    std::size_t prompt_tokens = 0;
    std::size_t completion_tokens = 0;
    std::size_t reasoning_tokens = 0;  // the thinking block, its tags included
};

struct Finish {
    FinishReason reason = FinishReason::stop;
    Usage usage;
    std::string message;  // for errors
    // Each prompt monitor's result, in EngineOptions order. Empty if the prompt wasn't finished.
    std::vector<monitor::Reading> readings;
};

// Each prompt monitor's result, sent once, when the prompt is in and before any Delta. Only an
// engine with probes sends it.
struct PromptRead {
    std::vector<monitor::Reading> readings;
};

// How much of the prompt has run: sent after each prefill step, the last with done == of, before
// any Delta. Only for a request that sets report_prefill.
struct Prefilled {
    std::size_t done = 0;
    std::size_t of = 0;
};
using Event = std::variant<Delta, Finish, PromptRead, Prefilled>;

struct Request {
    std::vector<std::int32_t> prompt;
    SamplingParams sampling;
    std::size_t max_tokens = 0;  // 0: as many as the context allows
    std::vector<std::string> stop;
    std::size_t top_logprobs = 0;
    // Route `<think>`...`</think>` to Delta::reasoning. Stop strings apply to the answer only.
    bool split_thinking = false;
    // Thinking tokens allowed before the engine inserts `</think>` itself.
    std::optional<std::size_t> thinking_budget;
    // How a chat template rendered the prompt; nothing for a plain prompt. Monitors are
    // calibrated for one way of rendering.
    std::optional<bool> enable_thinking;
    // Run the prompt, then finish with `stop` and generate nothing: for scoring and capture.
    bool prompt_only = false;
    // Send a Prefilled event after each prefill step, so a client can show progress before the
    // first token.
    bool report_prefill = false;
    // With prompt_only: run only the first `layers` layers, enough for what reads the hidden
    // states (0: all). The engine's prompt monitors must read below it.
    std::size_t layers = 0;
    // Reads this request's hidden states, on the engine's thread, while it runs.
    std::shared_ptr<observe::Consumer> consumer;
    // This request's ops (its behaviour), run on the engine's thread. Nothing: an unedited reply.
    std::shared_ptr<intervene::Pipeline> pipeline;
};

// One request's channel: the worker pushes events, the caller reads them.
class Job {
  public:
    // The next event, waiting up to `wait`; nothing if none came in time. The last event of every
    // job is a Finish.
    [[nodiscard]] std::optional<Event> next(std::chrono::milliseconds wait);
    // Asks the worker to stop this job. It finishes with FinishReason::cancelled within one step.
    void cancel() noexcept;
    [[nodiscard]] bool cancelled() const noexcept;

    // The request's limits, after defaults were applied.
    [[nodiscard]] std::size_t prompt_tokens() const noexcept { return prompt_tokens_; }
    [[nodiscard]] std::size_t max_tokens() const noexcept { return max_tokens_; }

  private:
    friend class Engine;
    void push(Event event);

    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<Event> events_;
    std::atomic<bool> cancelled_{false};
    std::size_t prompt_tokens_ = 0;
    std::size_t max_tokens_ = 0;
};

struct EngineOptions {
    std::size_t max_streams = 4;  // requests generating at once
    std::size_t max_queue = 16;   // requests waiting to start
    std::size_t context = 4096;   // positions per request: prompt plus reply
    std::size_t kv_tokens = 0;    // positions in the KV cache; 0 means max_streams * context
    model::KvType kv_type = model::KvType::f16;
    std::chrono::seconds request_timeout{600};
    std::size_t prefill_chunk = 32;  // prompt tokens per step
    std::size_t threads = 1;         // each step's matrix products and attention are split over these
    bool spin = true;                // waiting threads spin briefly before sleeping
    // Prompt monitors: each scores every request's prompt tokens, deciding before the first reply
    // token. model_sha256 is the served file's, which their calibration names.
    std::vector<std::shared_ptr<const monitor::Probe>> probes{};
    std::string model_sha256{};
    // A pause before every step, so tests of disconnects, queues and draining can rely on a
    // request still running. Always zero in the server.
    std::chrono::microseconds step_delay{0};
};

// Errors use runtime::Error from sampler.hpp.

struct Rejection {
    enum class Kind : std::uint8_t {
        invalid,  // the request can never run: bad parameters, or too long for the context
        busy,     // the queue is full; try again later
        closed,   // the engine is draining or stopped
    };
    Kind kind = Kind::invalid;
    std::string message;
};

struct Stats {
    std::size_t active = 0;
    std::size_t queued = 0;
    std::size_t kv_blocks_used = 0;
    std::size_t kv_blocks_total = 0;
    // Since the engine started: prompt tokens run, and tokens sampled. Rates come from differences.
    std::uint64_t prompt_tokens_total = 0;
    std::uint64_t generated_tokens_total = 0;
};

class Engine {
  public:
    // Maps the GGUF file, loads the model, tokenizer and chat template, and starts the worker.
    [[nodiscard]] static std::expected<std::unique_ptr<Engine>, Error> open(const std::string& path,
                                                                            EngineOptions options);
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) = delete;
    Engine& operator=(Engine&&) = delete;
    ~Engine();

    [[nodiscard]] const model::Config& config() const noexcept { return model_->config(); }
    [[nodiscard]] const tokenizer::Tokenizer& tokenizer() const noexcept { return *tokenizer_; }
    // The model's chat template, or nullptr if the file has none.
    [[nodiscard]] const chat::Template* chat_template() const noexcept { return template_.get(); }
    // The file name without its extension; the API's model id unless the server sets an alias.
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    // The file's quantisation as llama.cpp names it ("Q4_K_M"), from general.file_type; empty if unknown.
    [[nodiscard]] const std::string& file_type() const noexcept { return file_type_; }
    // The base model behaviours are made for ("Qwen3-1.7B"), from the file's metadata.
    [[nodiscard]] const std::string& base_model() const noexcept { return base_model_; }
    [[nodiscard]] const EngineOptions& options() const noexcept { return options_; }
    [[nodiscard]] std::size_t kv_block_bytes() const noexcept { return cache_->block_bytes(); }

    // Queues a request. Rejects it if it can never run, if the queue is full, or after close().
    [[nodiscard]] std::expected<std::shared_ptr<Job>, Rejection> submit(Request request);

    // Stops taking new requests; running and queued ones carry on. For a graceful drain.
    void stop_accepting();
    // True when nothing is running or queued.
    [[nodiscard]] bool idle() const;
    // Ends every running and queued request with FinishReason::shutdown and stops the worker.
    void close();

    [[nodiscard]] Stats stats() const;

  private:
    struct Running;
    Engine() = default;
    void run();
    void step(Running& r);
    void handle(Running& r, const Sampled& sampled, Delta& delta);
    void finish(Running& r, FinishReason reason, std::string message = {});
    [[nodiscard]] bool ends_turn(std::int32_t token) const;

    std::unique_ptr<gguf::File> file_;
    std::unique_ptr<model::Model> model_;
    std::unique_ptr<tokenizer::Tokenizer> tokenizer_;
    std::unique_ptr<chat::Template> template_;
    std::string name_;
    std::string file_type_;
    std::string base_model_;
    EngineOptions options_;
    std::vector<std::int32_t> end_of_turn_;  // the file's eos and eot ids
    std::vector<std::int32_t> unused_;       // padding entries, never sampled
    // The thinking tags' ids, or -1 when the vocabulary has none.
    std::int32_t think_open_ = -1;
    std::int32_t think_close_ = -1;

    // Touched only by the worker thread.
    std::unique_ptr<kernels::ThreadPool> pool_;
    std::unique_ptr<model::KvCache> cache_;
    std::unique_ptr<model::Scratch> scratch_;
    std::unique_ptr<Sampler> sampler_;

    // Shared between the worker and submitters, under mutex_.
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    struct Queued {
        std::shared_ptr<Job> job;
        Request request;
        std::chrono::steady_clock::time_point deadline;
    };
    std::deque<Queued> queue_;
    bool accepting_ = true;
    bool closing_ = false;
    std::size_t active_ = 0;
    std::size_t blocks_used_ = 0;
    // Written by the worker, read by stats() from any thread.
    std::atomic<std::uint64_t> prompt_tokens_total_{0};
    std::atomic<std::uint64_t> generated_tokens_total_{0};

    std::thread worker_;
};

[[nodiscard]] std::string_view to_string(FinishReason reason) noexcept;

}  // namespace tunvord::runtime
