#include "tunvord/runtime/engine.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <utility>

#include "tunvord/model/vocabulary.hpp"
#include "tunvord/runtime/text_stream.hpp"

namespace tunvord::runtime {

namespace {

std::size_t blocks_for(std::size_t positions) {
    return (positions + model::kBlockTokens - 1) / model::kBlockTokens;
}

// Leading whitespace, dropped from the start of the answer after a thinking block and from the
// start of the thinking itself (Qwen3 writes "<think>\n" and "</think>\n\n").
std::string_view trim_leading(std::string_view s, bool& trimming) {
    if (!trimming) {
        return s;
    }
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) {
        return {};
    }
    trimming = false;
    return s.substr(first);
}

}  // namespace

std::string_view to_string(FinishReason reason) noexcept {
    switch (reason) {
        case FinishReason::stop:
            return "stop";
        case FinishReason::length:
            return "length";
        case FinishReason::cancelled:
            return "cancelled";
        case FinishReason::timeout:
            return "timeout";
        case FinishReason::shutdown:
            return "shutdown";
        case FinishReason::error:
            return "error";
    }
    return "error";
}

// ---- Job ----

std::optional<Event> Job::next(std::chrono::milliseconds wait) {
    std::unique_lock lock(mutex_);
    if (!ready_.wait_for(lock, wait, [&] { return !events_.empty(); })) {
        return std::nullopt;
    }
    Event e = std::move(events_.front());
    events_.pop_front();
    return e;
}

void Job::cancel() noexcept { cancelled_.store(true, std::memory_order_relaxed); }

bool Job::cancelled() const noexcept { return cancelled_.load(std::memory_order_relaxed); }

void Job::push(Event event) {
    {
        const std::scoped_lock lock(mutex_);
        events_.push_back(std::move(event));
    }
    ready_.notify_one();
}

// ---- A running request ----

struct Engine::Running {
    std::shared_ptr<Job> job;
    Request request;
    std::chrono::steady_clock::time_point deadline;
    model::Sequence sequence;
    std::size_t prefilled = 0;  // prompt tokens already run
    std::vector<float> logits;  // for the next token, once the prompt is in
    std::vector<std::int32_t> output;
    TextStream content;
    TextStream reasoning{};
    bool thinking = false;            // inside <think>...</think>
    bool trim_content = false;        // drop the answer's leading whitespace (after a thinking block)
    bool trim_reasoning = true;       // drop the thinking's leading whitespace
    bool insert_close = false;        // the thinking budget ran out: the next token is </think>
    std::size_t thinking_tokens = 0;  // inside the block, tags excluded
    Usage usage;
    observe::Observer observer;
    std::vector<std::shared_ptr<monitor::ProbeScorer>> scorers;  // prompt monitors
    std::vector<monitor::Reading> readings;                      // once the prompt is in
    bool done = false;
};

// ---- Engine ----

std::expected<std::unique_ptr<Engine>, Error> Engine::open(const std::string& path, EngineOptions options) {
    auto fail = [](std::string m) { return std::unexpected(Error{std::move(m)}); };
    if (options.max_streams == 0 || options.context < 2 || options.prefill_chunk == 0) {
        return fail("max_streams, context and prefill_chunk must be positive");
    }
    std::unique_ptr<Engine> e(new Engine());
    e->options_ = std::move(options);
    const EngineOptions& opts = e->options_;

    auto file = gguf::File::open(path);
    if (!file) {
        return fail(file.error().message);
    }
    e->file_ = std::make_unique<gguf::File>(std::move(*file));
    if (auto t = e->file_->get_uint("general.file_type")) {
        // llama.cpp's llama_ftype values for the types this engine reads.
        static constexpr std::array<std::pair<std::uint64_t, const char*>, 10> kTypes{{{0, "F32"},
                                                                                       {1, "F16"},
                                                                                       {2, "Q4_0"},
                                                                                       {7, "Q8_0"},
                                                                                       {14, "Q4_K_S"},
                                                                                       {15, "Q4_K_M"},
                                                                                       {16, "Q5_K_S"},
                                                                                       {17, "Q5_K_M"},
                                                                                       {18, "Q6_K"},
                                                                                       {32, "BF16"}}};
        for (const auto& [value, label] : kTypes) {
            if (value == *t) {
                e->file_type_ = label;
            }
        }
    }
    // The base model a behaviour must match: "Qwen3-1.7B" from general.basename and size_label;
    // a file without them is named by its architecture and shape.
    if (auto base = e->file_->get_string("general.basename"); base && !base->empty()) {
        e->base_model_ = std::string(*base);
        if (auto size = e->file_->get_string("general.size_label"); size && !size->empty()) {
            e->base_model_ += "-" + std::string(*size);
        }
    }
    auto model = model::Model::load(*e->file_, opts.context);
    if (!model) {
        return fail(model.error().message);
    }
    e->model_ = std::make_unique<model::Model>(std::move(*model));
    if (e->model_->config().context != 0 && opts.context > e->model_->config().context) {
        return fail("context " + std::to_string(opts.context) + " is longer than the model's " +
                    std::to_string(e->model_->config().context));
    }

    for (const auto& probe : opts.probes) {
        if (probe->layer >= e->model_->config().layers ||
            probe->weights.size() != e->model_->config().hidden) {
            return fail("probe " + probe->name + " reads layer " + std::to_string(probe->layer) + " with " +
                        std::to_string(probe->weights.size()) + " weights; this model has " +
                        std::to_string(e->model_->config().layers) + " layers of " +
                        std::to_string(e->model_->config().hidden));
        }
    }

    auto vocabulary = model::read_vocabulary(*e->file_);
    if (!vocabulary) {
        return fail(vocabulary.error().message);
    }
    auto tok = tokenizer::Tokenizer::create(*vocabulary);
    if (!tok) {
        return fail(tok.error().message);
    }
    e->tokenizer_ = std::make_unique<tokenizer::Tokenizer>(std::move(*tok));
    for (std::size_t t = 0; t < vocabulary->types.size(); ++t) {
        if (vocabulary->types[t] == tokenizer::TokenType::unused) {
            e->unused_.push_back(static_cast<std::int32_t>(t));
        }
    }
    for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"}) {
        if (auto id = e->file_->get_uint(key)) {
            e->end_of_turn_.push_back(static_cast<std::int32_t>(*id));
        }
    }
    e->think_open_ = e->tokenizer_->find("<think>").value_or(-1);
    e->think_close_ = e->tokenizer_->find("</think>").value_or(-1);

    if (e->file_->find("tokenizer.chat_template") != nullptr) {
        auto source = e->file_->get_string("tokenizer.chat_template");
        if (!source) {
            return fail(source.error().message);
        }
        auto parsed = chat::Template::parse(*source);
        if (!parsed) {
            return fail("the model's chat template doesn't parse: " + parsed.error().message);
        }
        e->template_ = std::make_unique<chat::Template>(std::move(*parsed));
    }
    if (e->base_model_.empty()) {
        const auto& c = e->model_->config();
        e->base_model_ = c.architecture + "-" + std::to_string(c.layers) + "x" + std::to_string(c.hidden) +
                         "-" + std::to_string(c.vocab);
    }
    // The file name, not general.name: converters often fill that with a directory or hash.
    e->name_ = std::filesystem::path(path).stem().string();

    const std::size_t kv_tokens = opts.kv_tokens != 0 ? opts.kv_tokens : opts.max_streams * opts.context;
    e->cache_ = std::make_unique<model::KvCache>(e->model_->kv_shape(), blocks_for(kv_tokens), opts.kv_type);
    e->pool_ = std::make_unique<kernels::ThreadPool>(opts.threads, opts.spin);
    e->scratch_ = std::make_unique<model::Scratch>(e->model_->make_scratch(e->pool_.get()));
    e->sampler_ = std::make_unique<Sampler>(e->model_->config().vocab);
    e->worker_ = std::thread([raw = e.get()] { raw->run(); });
    return e;
}

Engine::~Engine() { close(); }

bool Engine::ends_turn(std::int32_t token) const {
    return tokenizer_->type(token) == tokenizer::TokenType::control ||
           std::ranges::find(end_of_turn_, token) != end_of_turn_.end();
}

std::expected<std::shared_ptr<Job>, Rejection> Engine::submit(Request request) {
    auto invalid = [](std::string m) {
        return std::unexpected(Rejection{Rejection::Kind::invalid, std::move(m)});
    };
    const std::size_t context = options_.context;
    const std::size_t n = request.prompt.size();
    if (n == 0) {
        return invalid("the prompt is empty");
    }
    if (n >= context) {
        return invalid("the prompt has " + std::to_string(n) + " tokens; the context holds " +
                       std::to_string(context) + ", so the prompt must be at most " +
                       std::to_string(context - 1));
    }
    if (request.max_tokens == 0) {
        request.max_tokens = context - n;
    } else if (n + request.max_tokens > context) {
        return invalid("the prompt has " + std::to_string(n) + " tokens and max_tokens is " +
                       std::to_string(request.max_tokens) + ", together more than the context of " +
                       std::to_string(context));
    }
    for (std::int32_t t : request.prompt) {
        if (t < 0 || static_cast<std::size_t>(t) >= config().vocab) {
            return invalid("token id " + std::to_string(t) + " is outside the vocabulary");
        }
    }
    if (auto ok = validate(request.sampling, config().vocab); !ok) {
        return invalid(ok.error().message);
    }
    if (request.layers != 0) {
        if (!request.prompt_only) {
            return invalid("a layer limit needs a prompt-only request");
        }
        if (request.layers > config().layers) {
            return invalid("the model has " + std::to_string(config().layers) + " layers, not " +
                           std::to_string(request.layers));
        }
        for (const auto& probe : options_.probes) {
            if (probe->layer >= request.layers) {
                return invalid("probe " + probe->name + " reads layer " + std::to_string(probe->layer) +
                               ", which a limit of " + std::to_string(request.layers) +
                               " layers doesn't run");
            }
        }
    }
    if (blocks_for(n + request.max_tokens) > cache_->total_blocks()) {
        return invalid("the request needs " + std::to_string(n + request.max_tokens) +
                       " positions of KV cache; the cache holds " +
                       std::to_string(cache_->total_blocks() * model::kBlockTokens));
    }

    auto job = std::make_shared<Job>();
    job->prompt_tokens_ = n;
    job->max_tokens_ = request.max_tokens;
    {
        const std::scoped_lock lock(mutex_);
        if (!accepting_ || closing_) {
            return std::unexpected(Rejection{Rejection::Kind::closed, "the server is shutting down"});
        }
        if (queue_.size() >= options_.max_queue) {
            return std::unexpected(
                Rejection{Rejection::Kind::busy, "the server is busy: " + std::to_string(queue_.size()) +
                                                     " requests are waiting, the most the queue holds"});
        }
        queue_.push_back(
            {job, std::move(request), std::chrono::steady_clock::now() + options_.request_timeout});
    }
    wake_.notify_one();
    return job;
}

void Engine::stop_accepting() {
    const std::scoped_lock lock(mutex_);
    accepting_ = false;
}

bool Engine::idle() const {
    const std::scoped_lock lock(mutex_);
    return queue_.empty() && active_ == 0;
}

void Engine::close() {
    {
        const std::scoped_lock lock(mutex_);
        accepting_ = false;
        closing_ = true;
    }
    wake_.notify_one();
    if (worker_.joinable()) {
        worker_.join();
    }
}

Stats Engine::stats() const {
    const std::scoped_lock lock(mutex_);
    return {active_,
            queue_.size(),
            blocks_used_,
            cache_->total_blocks(),
            prompt_tokens_total_.load(std::memory_order_relaxed),
            generated_tokens_total_.load(std::memory_order_relaxed)};
}

void Engine::run() {
    std::vector<std::unique_ptr<Running>> running;
    for (;;) {
        {
            std::unique_lock lock(mutex_);
            const auto now = std::chrono::steady_clock::now();
            // Drop queued jobs whose caller has gone or whose time ran out.
            for (auto it = queue_.begin(); it != queue_.end();) {
                if (it->job->cancelled() || now >= it->deadline) {
                    it->job->push(
                        Finish{it->job->cancelled() ? FinishReason::cancelled : FinishReason::timeout,
                               Usage{it->job->prompt_tokens(), 0, 0},
                               {},
                               {}});
                    it = queue_.erase(it);
                } else {
                    ++it;
                }
            }
            if (closing_) {
                for (auto& q : queue_) {
                    q.job->push(Finish{FinishReason::shutdown,
                                       Usage{q.job->prompt_tokens(), 0, 0},
                                       "the server is shutting down",
                                       {}});
                }
                queue_.clear();
                for (auto& r : running) {
                    finish(*r, FinishReason::shutdown, "the server is shutting down");
                }
                active_ = 0;
                blocks_used_ = 0;
                return;
            }
            // Start queued jobs in order while there is room. The first one waits for enough
            // free blocks, so a long request isn't overtaken forever by short ones.
            while (!queue_.empty() && running.size() < options_.max_streams) {
                Queued& q = queue_.front();
                const std::size_t needed = blocks_for(q.request.prompt.size() + q.request.max_tokens);
                if (cache_->free_blocks() < needed) {
                    break;
                }
                auto r = std::make_unique<Running>();
                r->job = std::move(q.job);
                r->deadline = q.deadline;
                r->request = std::move(q.request);
                queue_.pop_front();
                for (std::size_t b = 0; b < needed; ++b) {
                    if (auto block = cache_->allocate()) {  // always: free_blocks() was checked
                        r->sequence.blocks.push_back(*block);
                    }
                }
                r->content = TextStream(r->request.stop);
                r->usage.prompt_tokens = r->request.prompt.size();
                r->logits.resize(config().vocab);
                r->observer = observe::Observer(config().layers);
                for (const auto& probe : options_.probes) {
                    r->scorers.push_back(std::make_shared<monitor::ProbeScorer>(probe));
                    r->observer.add(r->scorers.back());
                }
                if (r->request.consumer) {
                    r->observer.add(r->request.consumer);
                }
                // A template that opens the thinking block itself ends the prompt with <think>.
                r->thinking =
                    r->request.split_thinking && think_open_ >= 0 && r->request.prompt.back() == think_open_;
                running.push_back(std::move(r));
            }
            active_ = running.size();
            blocks_used_ = cache_->total_blocks() - cache_->free_blocks();
            if (running.empty()) {
                wake_.wait(lock, [&] { return closing_ || !queue_.empty(); });
                continue;
            }
        }

        for (auto& r : running) {
            step(*r);
        }
        std::erase_if(running, [](const auto& r) { return r->done; });
        if (running.empty()) {
            const std::scoped_lock lock(mutex_);
            active_ = 0;
            blocks_used_ = cache_->total_blocks() - cache_->free_blocks();
        }
    }
}

void Engine::step(Running& r) {
    if (options_.step_delay.count() > 0) {
        std::this_thread::sleep_for(options_.step_delay);
    }
    if (r.job->cancelled()) {
        finish(r, FinishReason::cancelled);
        return;
    }
    if (std::chrono::steady_clock::now() >= r.deadline) {
        finish(r, FinishReason::timeout, "the request ran past the server's request timeout");
        return;
    }
    const auto& prompt = r.request.prompt;
    if (r.prefilled < prompt.size()) {
        const std::size_t n = std::min(options_.prefill_chunk, prompt.size() - r.prefilled);
        auto ok = model_->forward(*cache_, r.sequence, std::span(prompt).subspan(r.prefilled, n), r.logits,
                                  *scratch_, r.observer.hook(), r.request.pipeline.get(), r.request.layers);
        if (!ok) {
            finish(r, FinishReason::error, ok.error().message);
            return;
        }
        r.prefilled += n;
        prompt_tokens_total_.fetch_add(n, std::memory_order_relaxed);
        if (r.request.report_prefill) {
            r.job->push(Prefilled{r.prefilled, prompt.size()});
        }
        if (r.prefilled == prompt.size()) {
            for (const auto& scorer : r.scorers) {
                if (auto reading = monitor::read(*scorer, options_.model_sha256, r.request.enable_thinking)) {
                    r.readings.push_back(std::move(*reading));
                }
            }
            if (!options_.probes.empty()) {
                r.job->push(PromptRead{r.readings});
            }
            // Prompt monitors read no reply tokens, so the reply runs without them.
            r.observer = observe::Observer(config().layers);
            if (r.request.consumer) {
                r.observer.add(r.request.consumer);
            }
            if (r.request.prompt_only) {
                finish(r, FinishReason::stop);
            }
        }
        return;
    }

    // Padding entries are never chosen; the large negative logit makes their probability 0.
    for (std::int32_t t : unused_) {
        r.logits[static_cast<std::size_t>(t)] = -1e30F;
    }
    const Sampled sampled = r.insert_close
                                ? sampler_->describe(r.logits, think_close_, r.request.top_logprobs)
                                : sampler_->sample(r.request.sampling, r.logits, prompt, r.output,
                                                   r.output.size(), r.request.top_logprobs);
    r.insert_close = false;
    r.output.push_back(sampled.token);
    generated_tokens_total_.fetch_add(1, std::memory_order_relaxed);

    if (ends_turn(sampled.token)) {
        finish(r, FinishReason::stop);
        return;
    }
    ++r.usage.completion_tokens;
    Delta delta;
    handle(r, sampled, delta);
    // The token goes into the model next: tell the ops which part of the reply it belongs to.
    if (r.request.pipeline) {
        r.request.pipeline->enter(
            delta.tokens.back().reasoning ? intervene::Segment::thinking : intervene::Segment::answer,
            r.sequence.length);
    }
    const bool stopped = r.content.stopped();
    if (!delta.content.empty() || !delta.reasoning.empty() || !delta.tokens.empty()) {
        r.job->push(std::move(delta));
    }
    if (stopped) {
        finish(r, FinishReason::stop);
        return;
    }
    if (r.usage.completion_tokens >= r.request.max_tokens) {
        finish(r, FinishReason::length);
        return;
    }
    const std::array<std::int32_t, 1> next{sampled.token};
    auto ok = model_->forward(*cache_, r.sequence, next, r.logits, *scratch_, r.observer.hook(),
                              r.request.pipeline.get());
    if (!ok) {
        finish(r, FinishReason::error, ok.error().message);
    }
}

// Routes one generated token: thinking tags change the channel, other tokens add their bytes to
// the channel they are in.
void Engine::handle(Running& r, const Sampled& sampled, Delta& delta) {
    const std::int32_t t = sampled.token;
    GeneratedToken g{t, tokenizer_->decode(std::span(&t, 1)), sampled.logprob, sampled.top, r.thinking};
    const bool split = r.request.split_thinking && think_open_ >= 0 && think_close_ >= 0;

    if (split && !r.thinking && t == think_open_ && r.usage.completion_tokens == 1) {
        r.thinking = true;  // the model opened its thinking block itself
        g.reasoning = true;
        ++r.usage.reasoning_tokens;
    } else if (split && r.thinking && t == think_close_) {
        r.thinking = false;
        r.trim_content = true;
        g.reasoning = true;
        ++r.usage.reasoning_tokens;
    } else if (r.thinking) {
        ++r.usage.reasoning_tokens;
        ++r.thinking_tokens;
        const std::string text = r.reasoning.push(g.bytes);
        delta.reasoning += trim_leading(text, r.trim_reasoning);
        if (r.request.thinking_budget && r.thinking_tokens >= *r.request.thinking_budget) {
            r.insert_close = true;
        }
    } else {
        const std::string text = r.content.push(g.bytes);
        delta.content += trim_leading(text, r.trim_content);
    }
    if (!r.thinking && g.reasoning) {
        // The block just closed: whatever the reasoning stream held back belongs to it.
        delta.reasoning += r.reasoning.finish();
    }
    delta.tokens.push_back(std::move(g));
}

void Engine::finish(Running& r, FinishReason reason, std::string message) {
    if (r.done) {
        return;
    }
    if (reason == FinishReason::stop || reason == FinishReason::length) {
        Delta last;
        last.reasoning = r.reasoning.finish();
        last.content = std::string(trim_leading(r.content.finish(), r.trim_content));
        if (!last.content.empty() || !last.reasoning.empty()) {
            r.job->push(std::move(last));
        }
    }
    model::release(*cache_, r.sequence);
    r.job->push(Finish{reason, r.usage, std::move(message), std::move(r.readings)});
    r.done = true;
}

}  // namespace tunvord::runtime
