#include "behaviours.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <thread>
#include <utility>

#include "tunvord/intervene/control_vector.hpp"
#include "tunvord/model/prompt.hpp"
#include "tunvord/observe/observe.hpp"
#include "tunvord/observe/safetensors.hpp"
#include "tunvord/server/sha256.hpp"

namespace tunvord::server {

namespace {

constexpr std::string_view kMetadataKey = "tunvord.behaviour";
constexpr std::size_t kMaxTensorBytes = 256U << 20;
constexpr std::size_t kMaxFileBytes = 256U << 20;
constexpr std::size_t kMaxExamples = 256;
constexpr std::size_t kMaxExampleBytes = 4096;
constexpr std::size_t kNeuronsReturned = 100;

std::unexpected<ApiError> bad(std::string message, std::string param = {}) {
    return std::unexpected(ApiError{400, std::move(message), std::move(param), "invalid_request_error", {}});
}

std::string bytes_sha256(const void* data, std::size_t size) {
    Sha256 h;
    h.update(data, size);
    return h.hex();
}

// The model defaults: the lowest strength where the spike found the effect specific,
// per base model. A model not measured yet starts from Qwen3-1.7B's, and says so.
// The low-fluency zone on one side of a strength: from `from` outward, the fluency judge found
// fewer than half the outputs fluent. `fluent_to` is the grid point before it, where at least half
// were, so the edge lies somewhere between the two.
struct Zone {
    double from;
    double fluent_to;
};
struct Fluency {
    Zone low;
    Zone high;
};
struct Defaults {
    std::string_view measured_on;
    double concept_strength;
    double neuron_strength;
    std::size_t neuron_count;
    double transplant_alpha;
    // Measured by the fluency judge on spike run 2's outputs; empty where it hasn't been.
    std::optional<Fluency> concept_fluency;
    std::optional<Fluency> neuron_fluency;
};
constexpr std::array kDefaults = {
    std::pair<std::string_view, Defaults>{
        "Qwen3-1.7B",
        {"Qwen3-1.7B", 0.27, 9.5, 10, 1.0, Fluency{{-2.0, -1.0}, {2.0, 1.0}},
         Fluency{{-32.0, -16.0}, {64.0, 32.0}}}},
    std::pair<std::string_view, Defaults>{"Qwen3-4B",
                                          {"Qwen3-4B", 0.34, 8.7, 10, 1.0, std::nullopt, std::nullopt}},
};

Json zones(const std::optional<Fluency>& f) {
    if (!f) {
        return nullptr;
    }
    const auto side = [](const Zone& z) { return Json{{"from", z.from}, {"fluent_to", z.fluent_to}}; };
    return {{"low", side(f->low)}, {"high", side(f->high)}};
}

const Defaults& defaults_for(std::string_view base) {
    for (const auto& [name, d] : kDefaults) {
        if (name == base) {
            return d;
        }
    }
    return kDefaults.front().second;
}

// Waits for a job's Finish, resubmitting while the engine's queue is full.
std::expected<runtime::Finish, ApiError> run(runtime::Engine& engine, const runtime::Request& request) {
    for (int attempt = 0;; ++attempt) {
        auto job = engine.submit(request);
        if (!job) {
            if (job.error().kind == runtime::Rejection::Kind::busy && attempt < 600) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            return std::unexpected(ApiError{job.error().kind == runtime::Rejection::Kind::invalid ? 400 : 503,
                                            job.error().message,
                                            {},
                                            "invalid_request_error",
                                            {}});
        }
        for (;;) {
            auto event = (*job)->next(std::chrono::milliseconds(1000));
            if (event && std::holds_alternative<runtime::Finish>(*event)) {
                auto finish = std::get<runtime::Finish>(std::move(*event));
                if (finish.reason == runtime::FinishReason::error) {
                    return std::unexpected(ApiError{500, finish.message, {}, "server_error", {}});
                }
                return finish;
            }
        }
    }
}

// Mean of a layer's residual stream over a prompt's non-sink tokens (every token but the first),
// and each token's norm.
class Pooled final : public observe::Consumer {
  public:
    Pooled(std::size_t layer, std::size_t hidden) : layer_(layer), sum_(hidden) {}
    [[nodiscard]] std::vector<std::size_t> layers() const override { return {layer_}; }
    void residual(std::size_t /*layer*/, std::size_t position, std::span<const float> values) override {
        if (position == 0) {
            return;
        }
        double norm = 0;
        for (std::size_t i = 0; i < values.size() && i < sum_.size(); ++i) {
            sum_[i] += values[i];
            norm += static_cast<double>(values[i]) * values[i];
        }
        norms.push_back(static_cast<float>(std::sqrt(norm)));
        ++count_;
    }
    void rollback(std::size_t /*position*/) override {}
    [[nodiscard]] std::vector<double> mean() const {
        std::vector<double> m(sum_.size());
        for (std::size_t i = 0; i < m.size(); ++i) {
            m[i] = count_ == 0 ? 0 : sum_[i] / static_cast<double>(count_);
        }
        return m;
    }
    std::vector<float> norms;

  private:
    std::size_t layer_;
    std::vector<double> sum_;
    std::size_t count_ = 0;
};

// Mean MLP neuron activations (mlp.hook_post) of every layer over a prompt's non-sink tokens.
// It reads through the write path, since observe only reads the residual stream, and never
// changes a value.
class NeuronMeans final : public intervene::Op {
  public:
    NeuronMeans(std::size_t layers, std::size_t ffn)
        : layers_(layers), ffn_(ffn), sums_(std::make_shared<std::vector<double>>(layers * ffn)) {
        schedule.segment = intervene::Segment::prompt;
        schedule.begin = 1;
    }
    [[nodiscard]] std::string_view name() const noexcept override { return "neuron-means"; }
    [[nodiscard]] std::vector<intervene::HookSite> sites() const override {
        std::vector<intervene::HookSite> s;
        s.reserve(layers_);
        for (std::size_t l = 0; l < layers_; ++l) {
            s.push_back({l, model::Site::mlp_post});
        }
        return s;
    }
    void apply(const intervene::HookSite& at, std::size_t /*offset*/,
               std::span<float> values) const override {
        double* row = sums_->data() + at.layer * ffn_;
        for (std::size_t j = 0; j < ffn_ && j < values.size(); ++j) {
            row[j] += values[j];
        }
        if (at.layer == 0) {
            ++*count_;
        }
    }
    [[nodiscard]] Json params() const override { return Json::object(); }
    [[nodiscard]] std::map<std::string, std::vector<float>> tensors() const override { return {}; }
    [[nodiscard]] std::vector<double> mean() const {
        std::vector<double> m(*sums_);
        for (double& v : m) {
            v = *count_ == 0 ? 0 : v / static_cast<double>(*count_);
        }
        return m;
    }

  private:
    std::size_t layers_;
    std::size_t ffn_;
    std::shared_ptr<std::vector<double>> sums_;
    std::shared_ptr<std::size_t> count_ = std::make_shared<std::size_t>(0);
};

// Running per-neuron sums over examples' pooled means, for a standardised difference.
struct Moments {
    std::vector<double> sum, sumsq;
    std::size_t n = 0;
    void add(const std::vector<double>& x) {
        if (sum.empty()) {
            sum.assign(x.size(), 0);
            sumsq.assign(x.size(), 0);
        }
        for (std::size_t i = 0; i < x.size(); ++i) {
            sum[i] += x[i];
            sumsq[i] += x[i] * x[i];
        }
        ++n;
    }
    [[nodiscard]] double mean(std::size_t i) const { return sum[i] / static_cast<double>(n); }
    [[nodiscard]] double variance(std::size_t i) const {
        const double m = mean(i);
        return std::max(0.0, sumsq[i] / static_cast<double>(n) - m * m);
    }
};

std::expected<std::vector<std::string>, ApiError> texts(const Json& body, const std::string& key) {
    const auto it = body.find(key);
    if (it == body.end() || !it->is_array() || it->empty()) {
        return bad(key + " must be a list of example sentences", key);
    }
    if (it->size() > kMaxExamples) {
        return bad(key + " holds at most " + std::to_string(kMaxExamples) + " examples", key);
    }
    std::vector<std::string> out;
    for (const auto& t : *it) {
        if (!t.is_string() || t.get<std::string>().empty() ||
            t.get<std::string>().size() > kMaxExampleBytes) {
            return bad("each of " + key + " is a sentence of 1 to 4096 bytes", key);
        }
        out.push_back(t.get<std::string>());
    }
    return out;
}

std::expected<std::size_t, ApiError> layer_from(const Json& body, std::size_t layers, std::size_t fallback) {
    const auto it = body.find("layer");
    if (it == body.end() || it->is_null()) {
        return fallback;
    }
    if (!it->is_number_integer() || it->get<std::int64_t>() < 0 ||
        it->get<std::uint64_t>() >= static_cast<std::uint64_t>(layers)) {
        return bad("layer must be 0 to " + std::to_string(layers - 1), "layer");
    }
    return it->get<std::size_t>();
}

// A chat prompt and, for each token, whether every byte of it came from the content of message
// `index` (the user's own words, not the template's).
struct Marked {
    std::vector<std::int32_t> tokens;
    std::vector<std::string> pieces;  // each token's text
    std::size_t content_begin = 0;
    std::size_t content_end = 0;
};

std::expected<Marked, ApiError> render(const runtime::Engine& engine, const Json& messages, bool thinking,
                                       const std::string& param) {
    const chat::Template* tmpl = engine.chat_template();
    if (tmpl == nullptr) {
        return bad("the model file has no chat template", param);
    }
    chat::Inputs inputs;
    inputs.set("messages", messages);
    inputs.set("add_generation_prompt", true);
    inputs.set("enable_thinking", thinking);
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    if (localtime_r(&now, &local) != nullptr) {
        inputs.set_clock(local);
    }
    auto rendered = tmpl->render(inputs);
    if (!rendered) {
        return bad("the chat template rejected the messages: " + rendered.error().message, param);
    }
    auto ids = model::encode_prompt(engine.tokenizer(), *rendered);
    if (!ids) {
        return bad(ids.error().message, param);
    }
    // The last user message: whose content a transplant edits.
    int target = -1;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (text_at(messages[i], "role") == "user") {
            target = static_cast<int>(i);
        }
    }
    Marked m;
    m.tokens = std::move(*ids);
    std::size_t at = 0;
    bool found = false;
    for (std::size_t t = 0; t < m.tokens.size(); ++t) {
        const std::string piece = engine.tokenizer().decode(std::span(m.tokens).subspan(t, 1));
        m.pieces.push_back(piece);
        bool content = !piece.empty() && at + piece.size() <= rendered->text.text.size();
        for (std::size_t b = at; content && b < at + piece.size(); ++b) {
            const auto& o = rendered->origins[rendered->text.origin[b]];
            content = o.input && o.message == target && o.field == "content";
        }
        if (content) {
            if (!found) {
                m.content_begin = t;
                found = true;
            }
            m.content_end = t + 1;
        }
        at += piece.size();
    }
    if (at != rendered->text.text.size() || !found) {
        return bad("couldn't find the user's words among the prompt's tokens", param);
    }
    return m;
}

std::expected<std::pair<std::size_t, std::size_t>, ApiError> span_from(const Json& body,
                                                                       const std::string& key,
                                                                       const Marked& m) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) {
        return std::pair{m.content_begin, m.content_end};
    }
    if (!it->is_array() || it->size() != 2 || !(*it)[0].is_number_unsigned() ||
        !(*it)[1].is_number_unsigned()) {
        return bad(key + " is [first, end) token positions", key);
    }
    const auto a = (*it)[0].get<std::size_t>();
    const auto b = (*it)[1].get<std::size_t>();
    if (a >= b || a < m.content_begin || b > m.content_end) {
        return bad(key + " must lie inside the user's words, positions " + std::to_string(m.content_begin) +
                       " to " + std::to_string(m.content_end),
                   key);
    }
    return std::pair{a, b};
}

Json pieces(const Marked& m) {
    Json list = Json::array();
    for (std::size_t t = m.content_begin; t < m.content_end; ++t) {
        list.push_back({t, m.pieces[t]});
    }
    return list;
}

// A file's SHA-256, or "" if it can't be read for any reason: then nothing is cached.
std::string hash_or_empty(const std::filesystem::path& file) {
    try {
        return sha256_file(file).value_or("");
    } catch (const std::exception&) {
        return {};
    }
}

}  // namespace

Behaviours::Behaviours(runtime::Engine& engine, bool default_thinking, std::filesystem::path concept_cache,
                       const std::filesystem::path& model_file)
    : engine_(engine), default_thinking_(default_thinking), concept_cache_(std::move(concept_cache)) {
    const auto& c = engine.config();
    target_ = {engine.base_model(), engine.options().model_sha256, c.layers, c.hidden, c.ffn};
    // A cache entry is tied to its model file by the file's hash. Without one, nothing is kept.
    if (concept_cache_.empty()) {
        return;
    }
    if (!target_.model_sha256.empty()) {
        std::promise<std::string> known;
        known.set_value(target_.model_sha256);
        hash_ = known.get_future().share();
    } else if (!model_file.empty()) {
        hash_ = std::async(std::launch::async, hash_or_empty, model_file).share();
    } else {
        concept_cache_.clear();
    }
}

std::filesystem::path Behaviours::concept_dir() const {
    if (concept_cache_.empty() || !hash_.valid()) {
        return {};
    }
    const std::string& hash = hash_.get();
    return hash.empty() ? std::filesystem::path() : concept_cache_ / hash;
}

std::string Behaviours::put_tensor(std::vector<float> values) {
    const std::string ref = "sha256:" + bytes_sha256(values.data(), values.size() * sizeof(float));
    const std::scoped_lock lock(mutex_);
    if (tensors_.contains(ref)) {
        return ref;
    }
    tensor_bytes_ += values.size() * sizeof(float);
    tensors_.emplace(ref, std::move(values));
    tensor_order_.push_back(ref);
    while (tensor_bytes_ > kMaxTensorBytes && tensor_order_.size() > 1) {
        const auto old = tensors_.find(tensor_order_.front());
        tensor_bytes_ -= old->second.size() * sizeof(float);
        tensors_.erase(old);
        tensor_order_.pop_front();
    }
    return ref;
}

std::optional<std::vector<float>> Behaviours::tensor(std::string_view ref) const {
    const std::scoped_lock lock(mutex_);
    const auto it = tensors_.find(ref);
    if (it == tensors_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::string Behaviours::put_file(std::string bytes) {
    const std::string sha = bytes_sha256(bytes.data(), bytes.size());
    const std::scoped_lock lock(mutex_);
    if (files_.contains(sha)) {
        return sha;
    }
    file_bytes_ += bytes.size();
    files_.emplace(sha, std::move(bytes));
    file_order_.push_back(sha);
    while (file_bytes_ > kMaxFileBytes && file_order_.size() > 1) {
        const auto old = files_.find(file_order_.front());
        file_bytes_ -= old->second.size();
        files_.erase(old);
        file_order_.pop_front();
    }
    return sha;
}

std::expected<Resolved, ApiError> Behaviours::resolve(const Json& behaviour) const {
    std::expected<intervene::Loaded, intervene::Error> loaded = std::unexpected(intervene::Error{});
    if (behaviour.is_string()) {
        std::string sha = behaviour.get<std::string>();
        if (sha.starts_with("sha256:")) {
            sha = sha.substr(7);
        }
        const auto file = download(sha);
        if (!file) {
            return bad("no behaviour with sha256 " + sha + " here; upload it to /v1/tunvord/behaviours first",
                       "tunvord.behaviour");
        }
        auto parsed = observe::SafeTensors::parse(std::as_bytes(std::span(*file)));
        if (!parsed) {
            return bad("the stored behaviour doesn't parse: " + parsed.error().message, "tunvord.behaviour");
        }
        const Json manifest = Json::parse(parsed->metadata.at(std::string(kMetadataKey)), nullptr, false);
        loaded = intervene::from_manifest(manifest, target_,
                                          [&](std::string_view ref) -> std::optional<std::vector<float>> {
                                              const auto t = parsed->tensors.find(ref);
                                              if (t == parsed->tensors.end()) {
                                                  return std::nullopt;
                                              }
                                              auto f = t->second.floats();
                                              return f ? std::optional(std::move(*f)) : std::nullopt;
                                          });
    } else {
        const std::string text = behaviour.dump();
        if (text.size() > intervene::kMaxManifestBytes * 64) {
            return bad("the behaviour is too large; upload it as a file", "tunvord.behaviour");
        }
        loaded = intervene::from_manifest(behaviour, target_,
                                          [this](std::string_view ref) { return tensor(ref); });
    }
    if (!loaded) {
        return bad("tunvord.behaviour: " + loaded.error().message, "tunvord.behaviour");
    }
    const auto& b = loaded->behaviour;
    Resolved r;
    r.edits_prompt = b.edits_prompt();
    r.pipeline = std::make_shared<intervene::Pipeline>(b.ops, target_.layers);
    const std::string canonical = b.canonical();
    Json ops = Json::array();
    for (const auto& op : b.ops) {
        ops.push_back({{"op", op->name()}, {"segment", intervene::to_string(op->schedule.segment)}});
    }
    r.summary = {{"behaviour_sha256", bytes_sha256(canonical.data(), canonical.size())},
                 {"name", b.name},
                 {"ops", ops},
                 {"edits_prompt", r.edits_prompt}};
    if (!loaded->warnings.empty()) {
        r.summary["warnings"] = loaded->warnings;
    }
    return r;
}

std::expected<Json, ApiError> Behaviours::concept_from(const Json& body, const Progress& progress) {
    const auto start = std::chrono::steady_clock::now();
    if (!body.is_object()) {
        return bad("the body must be a JSON object");
    }
    auto examples = texts(body, "examples");
    if (!examples) {
        return std::unexpected(examples.error());
    }
    auto twins = texts(body, "twins");
    if (!twins) {
        return std::unexpected(twins.error());
    }
    const auto& c = engine_.config();
    auto layer = layer_from(body, c.layers, c.layers / 2);
    if (!layer) {
        return std::unexpected(layer.error());
    }
    const std::string key = Json{{"examples", *examples}, {"twins", *twins}, {"layer", *layer}}.dump();
    {
        const std::scoped_lock lock(mutex_);
        if (const auto it = concepts_.find(key); it != concepts_.end()) {
            return it->second;
        }
    }
    // A concept built before, on this model file: its direction goes back in the tensor store.
    const std::filesystem::path folder = concept_dir();
    const std::filesystem::path cached = folder.empty() ? folder : folder / (sha256_text(key) + ".json");
    if (!cached.empty()) {
        std::ifstream in(cached, std::ios::binary);
        Json saved = in ? Json::parse(in, nullptr, /*allow_exceptions=*/false) : Json();
        if (saved.is_object() && saved.contains("direction_values") && saved["direction_values"].is_array() &&
            saved["direction_values"].size() == c.hidden) {
            std::vector<float> values = saved["direction_values"].get<std::vector<float>>();
            saved.erase("direction_values");
            saved["direction"] = put_tensor(std::move(values));
            saved["cached"] = true;
            saved["ms"] = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - start)
                              .count();
            if (progress) {
                progress(examples->size() + twins->size(), examples->size() + twins->size());
            }
            const std::scoped_lock lock(mutex_);
            concepts_[key] = saved;
            return saved;
        }
    }
    const std::size_t total = examples->size() + twins->size();
    std::size_t done = 0;
    if (progress) {
        progress(0, total);
    }

    std::vector<double> direction(c.hidden, 0);
    std::vector<float> norms;
    Moments neurons_pos;
    Moments neurons_neg;
    for (int side = 0; side < 2; ++side) {
        const auto& list = side == 0 ? *examples : *twins;
        for (const auto& text : list) {
            auto ids = engine_.tokenizer().encode(text, tokenizer::Specials::as_text);
            if (!ids || ids->size() < 2) {
                return bad("each example needs at least two tokens: \"" + text + "\"",
                           side == 0 ? "examples" : "twins");
            }
            auto pooled = std::make_shared<Pooled>(*layer, c.hidden);
            auto means = std::make_shared<NeuronMeans>(c.layers, c.ffn);
            runtime::Request request;
            request.prompt = std::move(*ids);
            request.max_tokens = 1;
            request.prompt_only = true;
            request.consumer = pooled;
            request.pipeline = std::make_shared<intervene::Pipeline>(
                std::vector<std::shared_ptr<const intervene::Op>>{means}, c.layers);
            auto finished = run(engine_, request);
            if (!finished) {
                return std::unexpected(finished.error());
            }
            const auto m = pooled->mean();
            const double sign =
                side == 0 ? 1.0 / static_cast<double>(list.size()) : -1.0 / static_cast<double>(list.size());
            for (std::size_t i = 0; i < c.hidden; ++i) {
                direction[i] += sign * m[i];
            }
            norms.insert(norms.end(), pooled->norms.begin(), pooled->norms.end());
            (side == 0 ? neurons_pos : neurons_neg).add(means->mean());
            if (progress) {
                progress(++done, total);
            }
        }
    }
    std::vector<float> d(direction.begin(), direction.end());
    const std::vector<float> kept = cached.empty() ? std::vector<float>() : d;
    double length = 0;
    for (double v : direction) {
        length += v * v;
    }
    std::ranges::nth_element(norms, norms.begin() + static_cast<std::ptrdiff_t>(norms.size() / 2));
    const float norm = norms[norms.size() / 2];

    // Neurons ranked by the standardised difference of their mean activation, over all layers.
    std::vector<std::pair<double, std::size_t>> ranked;
    ranked.reserve(neurons_pos.sum.size());
    for (std::size_t j = 0; j < neurons_pos.sum.size(); ++j) {
        const double delta = neurons_pos.mean(j) - neurons_neg.mean(j);
        const double spread = std::sqrt((neurons_pos.variance(j) + neurons_neg.variance(j)) / 2 + 1e-6);
        ranked.emplace_back(delta / spread, j);
    }
    const std::size_t top = std::min(kNeuronsReturned, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(top), ranked.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    Json neurons = Json::array();
    for (std::size_t k = 0; k < top; ++k) {
        const std::size_t j = ranked[k].second;
        neurons.push_back({j / c.ffn, j % c.ffn, neurons_pos.mean(j) - neurons_neg.mean(j), ranked[k].first});
    }

    Json out = {
        {"layer", *layer},
        {"site", intervene::HookSite{*layer, model::Site::resid_post}.name()},
        {"norm", norm},
        {"direction", put_tensor(std::move(d))},
        {"direction_length", std::sqrt(length)},
        {"pooling", "mean over every token but the first"},
        {"examples", examples->size()},
        {"twins", twins->size()},
        {"examples_sha256", sha256_text(key)},
        {"neurons", neurons},
        {"cached", false},
        {"ms", std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start)
                   .count()}};
    if (!cached.empty()) {
        // Best effort: a cache that can't be written only means the next start builds it again.
        Json saved = out;
        saved.erase("direction");
        saved.erase("ms");
        saved.erase("cached");
        saved["direction_values"] = kept;
        std::error_code ec;
        std::filesystem::create_directories(folder, ec);
        const auto partial = cached.string() + ".part";
        if (std::ofstream f(partial, std::ios::binary | std::ios::trunc); f) {
            f << saved.dump();
            f.close();
            if (f) {
                std::filesystem::rename(partial, cached, ec);
            }
        }
    }
    const std::scoped_lock lock(mutex_);
    concepts_[key] = out;
    return out;
}

std::expected<Json, ApiError> Behaviours::transplant_from(const Json& body) {
    if (!body.is_object()) {
        return bad("the body must be a JSON object");
    }
    const auto& c = engine_.config();
    if (!body.contains("source") || !body["source"].is_string() ||
        body["source"].get<std::string>().empty()) {
        return bad("source is the prompt whose thoughts are transplanted", "source");
    }
    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        return bad("messages is the target conversation, as a chat request sends it", "messages");
    }
    auto layer = layer_from(body, c.layers,
                            static_cast<std::size_t>(std::lround(0.1 * static_cast<double>(c.layers))));
    if (!layer) {
        return std::unexpected(layer.error());
    }
    if (body.contains("enable_thinking") && !body["enable_thinking"].is_boolean()) {
        return bad("enable_thinking must be true or false", "enable_thinking");
    }
    const bool thinking = body.value("enable_thinking", default_thinking_);
    const Json source_messages = Json::array({{{"role", "user"}, {"content", body["source"]}}});
    auto source = render(engine_, source_messages, thinking, "source");
    auto target = render(engine_, body["messages"], thinking, "messages");
    if (!source || !target) {
        return std::unexpected(!source ? source.error() : target.error());
    }
    auto s_span = span_from(body, "source_span", *source);
    auto t_span = span_from(body, "target_span", *target);
    if (!s_span || !t_span) {
        return std::unexpected(!s_span ? s_span.error() : t_span.error());
    }
    // Without spans: the words that differ, found by trimming the tokens the two share at the
    // start and end of the user's words. Either way they align from the end, over the shorter.
    if (!body.contains("source_span") && !body.contains("target_span")) {
        auto [sa, sb] = *s_span;
        auto [ta, tb] = *t_span;
        while (sa + 1 < sb && ta + 1 < tb && source->tokens[sa] == target->tokens[ta]) {
            ++sa;
            ++ta;
        }
        while (sb - 1 > sa && tb - 1 > ta && source->tokens[sb - 1] == target->tokens[tb - 1]) {
            --sb;
            --tb;
        }
        *s_span = {sa, sb};
        *t_span = {ta, tb};
    }
    const std::size_t rows = std::min(
        {s_span->second - s_span->first, t_span->second - t_span->first, intervene::kMaxTransplantRows});
    const std::size_t s_begin = s_span->second - rows;
    const std::size_t t_begin = t_span->second - rows;

    auto capture = std::make_shared<observe::ResidualCapture>(std::vector<std::size_t>{*layer}, c.hidden);
    runtime::Request request;
    request.prompt = source->tokens;
    request.max_tokens = 1;
    request.prompt_only = true;
    request.consumer = capture;
    if (auto finished = run(engine_, request); !finished) {
        return std::unexpected(finished.error());
    }
    const auto all = capture->values(0);
    std::vector<float> taken(all.begin() + static_cast<std::ptrdiff_t>(s_begin * c.hidden),
                             all.begin() + static_cast<std::ptrdiff_t>((s_begin + rows) * c.hidden));
    Json links = Json::array();
    for (std::size_t i = 0; i < rows; ++i) {
        links.push_back({s_begin + i, t_begin + i});
    }
    return Json{{"layer", *layer},
                {"site", intervene::HookSite{*layer, model::Site::resid_post}.name()},
                {"begin", t_begin},
                {"rows", rows},
                {"source", put_tensor(std::move(taken))},
                {"source_tokens", pieces(*source)},
                {"target_tokens", pieces(*target)},
                {"source_span", {s_begin, s_begin + rows}},
                {"target_span", {t_begin, t_begin + rows}},
                {"links", links},
                {"target_prompt_tokens", target->tokens.size()}};
}

// A behaviour file (safetensors with the manifest in its metadata), checked against the target.
std::expected<intervene::Loaded, ApiError> Behaviours::load_file(std::string_view body) const {
    if (body.size() > kMaxFileBytes) {
        return bad("a behaviour file is at most 256 MiB");
    }
    auto parsed = observe::SafeTensors::parse(std::as_bytes(std::span(body)));
    if (!parsed) {
        return bad("not a behaviour file: " + parsed.error().message);
    }
    const auto meta = parsed->metadata.find(kMetadataKey);
    if (meta == parsed->metadata.end() || meta->second.size() > intervene::kMaxManifestBytes) {
        return bad("not a behaviour file: its metadata has no tunvord.behaviour manifest");
    }
    const Json manifest = Json::parse(meta->second, nullptr, false);
    if (manifest.is_discarded()) {
        return bad("the behaviour's manifest isn't valid JSON");
    }
    auto loaded = intervene::from_manifest(manifest, target_,
                                           [&](std::string_view ref) -> std::optional<std::vector<float>> {
                                               const auto t = parsed->tensors.find(ref);
                                               if (t == parsed->tensors.end()) {
                                                   return std::nullopt;
                                               }
                                               auto f = t->second.floats();
                                               return f ? std::optional(std::move(*f)) : std::nullopt;
                                           });
    if (!loaded) {
        return bad(loaded.error().message);
    }
    return std::move(*loaded);
}

std::expected<Json, ApiError> Behaviours::upload(std::string_view body, bool json,
                                                 const VectorOptions& vector) {
    std::expected<intervene::Loaded, intervene::Error> loaded = std::unexpected(intervene::Error{});
    if (json) {
        const Json manifest = Json::parse(body, nullptr, false);
        if (manifest.is_discarded()) {
            return bad("the body isn't valid JSON");
        }
        loaded =
            intervene::from_manifest(manifest, target_, [this](std::string_view ref) { return tensor(ref); });
    } else if (body.starts_with("GGUF")) {
        // A llama.cpp control vector, applied as llama.cpp applies it.
        auto cv = intervene::read_control_vector(std::as_bytes(std::span(body)));
        if (!cv) {
            return bad(cv.error().message);
        }
        loaded = intervene::import_control_vector(*cv, vector.scale, vector.layers, target_,
                                                  vector.name.empty() ? "control vector" : vector.name);
    } else {
        auto file = load_file(body);
        if (!file) {
            return std::unexpected(file.error());
        }
        loaded = std::move(*file);
    }
    if (!loaded) {
        return bad(loaded.error().message);
    }
    // Stored in its file form, whatever it arrived as. Its tensors also go into the tensor store,
    // so a manifest that names them by sha256 (as the Playground's own state does) runs again.
    observe::SafeTensorsWriter writer;
    for (const auto& [name, values] : loaded->behaviour.named_tensors()) {
        writer.add(name, values, {values.size()});
        put_tensor(values);
    }
    const auto bytes = writer.take({{std::string(kMetadataKey), loaded->behaviour.manifest(false).dump()}});
    std::string file(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    const std::string sha = put_file(std::move(file));
    Json out = {{"sha256", sha}, {"manifest", loaded->behaviour.manifest(false)}};
    if (!loaded->warnings.empty()) {
        out["warnings"] = loaded->warnings;
    }
    return out;
}

std::expected<Behaviours::Vector, ApiError> Behaviours::control_vector(std::string_view sha256) const {
    const auto file = download(sha256);
    if (!file) {
        return std::unexpected(
            ApiError{404, "no behaviour with that sha256 here", {}, "invalid_request_error", {}});
    }
    auto loaded = load_file(*file);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    auto out = intervene::export_control_vector(loaded->behaviour, target_, engine_.config().architecture);
    if (!out) {
        return bad(out.error().message);
    }
    return Vector{intervene::write_control_vector(out->vector), std::move(out->warnings)};
}

std::optional<std::string> Behaviours::download(std::string_view sha256) const {
    const std::scoped_lock lock(mutex_);
    const auto it = files_.find(sha256);
    if (it == files_.end()) {
        return std::nullopt;
    }
    return it->second;
}

Json Behaviours::about() const {
    const auto& c = engine_.config();
    const Defaults& d = defaults_for(target_.base_model);
    const bool measured = d.measured_on == target_.base_model;
    return {
        {"base_model", target_.base_model},
        {"layers", c.layers},
        {"hidden", c.hidden},
        {"ffn", c.ffn},
        {"schema_version", intervene::kSchemaVersion},
        {"defaults",
         {{"measured_on", d.measured_on},
          {"measured_here", measured},
          {"concept", {{"layer", c.layers / 2}, {"strength", d.concept_strength}, {"segment", "generated"}}},
          {"neurons",
           {{"count", d.neuron_count},
            {"mode", "add"},
            {"strength", d.neuron_strength},
            {"segment", "generated"}}},
          {"transplant",
           {{"layer", static_cast<std::size_t>(std::lround(0.1 * static_cast<double>(c.layers)))},
            {"alpha", d.transplant_alpha}}}}},
        // The smallest model each op is known to work on (spike run 2); null: not yet known.
        {"smallest_size", {{"concept", nullptr}, {"neurons", nullptr}, {"transplant", "Qwen3-1.7B"}}},
        // The low-fluency zones, only for the model they were measured on: null otherwise.
        {"fluency", measured && (d.concept_fluency || d.neuron_fluency)
                        ? Json{{"judge", "Qwen/Qwen2.5-7B-Instruct"},
                               {"concept", zones(d.concept_fluency)},
                               {"neurons", zones(d.neuron_fluency)}}
                        : Json(nullptr)}};
}

}  // namespace tunvord::server
