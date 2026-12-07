#include "tunvord/model/model.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <utility>

namespace tunvord::model {

namespace {

std::unexpected<Error> fail(std::string message) { return std::unexpected(Error{std::move(message)}); }

kernels::WeightType weight_type(gguf::TensorType type) {
    switch (type) {
        case gguf::TensorType::f32:
            return kernels::WeightType::f32;
        case gguf::TensorType::f16:
            return kernels::WeightType::f16;
        case gguf::TensorType::bf16:
            return kernels::WeightType::bf16;
        case gguf::TensorType::q8_0:
            return kernels::WeightType::q8_0;
        case gguf::TensorType::q4_0:
            return kernels::WeightType::q4_0;
        case gguf::TensorType::q4_k:
            return kernels::WeightType::q4_k;
        case gguf::TensorType::q5_k:
            return kernels::WeightType::q5_k;
        case gguf::TensorType::q6_k:
            return kernels::WeightType::q6_k;
    }
    std::unreachable();
}

// Reads tensors by name and checks their shapes, so a mismatched file fails at load with the
// tensor's name rather than misbehaving later.
class Tensors {
  public:
    explicit Tensors(const gguf::File& file) : file_(file) {}

    [[nodiscard]] std::expected<kernels::Matrix, Error> matrix(const std::string& name, std::size_t rows,
                                                               std::size_t cols) const {
        const gguf::Tensor* t = file_.tensor(name);
        if (t == nullptr) {
            return fail("missing tensor " + name);
        }
        if (t->shape.size() != 2 || t->shape[0] != cols || t->shape[1] != rows) {
            return fail("tensor " + name + " has the wrong shape: expected " + std::to_string(rows) +
                        " rows of " + std::to_string(cols));
        }
        return kernels::Matrix{weight_type(t->type), t->data.data(), rows, cols};
    }

    [[nodiscard]] std::expected<std::vector<float>, Error> vector(const std::string& name,
                                                                  std::size_t size) const {
        const gguf::Tensor* t = file_.tensor(name);
        if (t == nullptr) {
            return fail("missing tensor " + name);
        }
        if (t->shape.size() != 1 || t->shape[0] != size) {
            return fail("tensor " + name + " has the wrong shape: expected " + std::to_string(size) +
                        " values");
        }
        std::vector<float> out(size);
        kernels::dequantize_row(weight_type(t->type), t->data.data(), out);
        return out;
    }

  private:
    const gguf::File& file_;
};

}  // namespace

std::expected<Config, Error> Config::read(const gguf::File& file) {
    Config c;
    auto arch = file.get_string("general.architecture");
    if (!arch) {
        return fail(arch.error().message);
    }
    c.architecture = *arch;
    if (c.architecture != "qwen3") {
        return fail("architecture " + c.architecture + " is not supported (qwen3 is)");
    }
    const std::string p = c.architecture + ".";
    std::string problem;
    auto size = [&](const std::string& key) -> std::size_t {
        auto v = file.get_uint(p + key);
        if (!v || *v == 0 || *v > (1ULL << 32)) {
            problem = v ? "key " + p + key + " is out of range" : v.error().message;
            return 0;
        }
        return static_cast<std::size_t>(*v);
    };
    c.hidden = size("embedding_length");
    c.ffn = size("feed_forward_length");
    c.layers = size("block_count");
    c.heads = size("attention.head_count");
    c.kv_heads = size("attention.head_count_kv");
    c.head_dim = size("attention.key_length");
    c.context = size("context_length");
    if (!problem.empty()) {
        return fail(problem);
    }
    auto tokens = file.get_strings("tokenizer.ggml.tokens");
    if (!tokens) {
        return fail(tokens.error().message);
    }
    c.vocab = tokens->size();
    auto theta = file.get_float(p + "rope.freq_base");
    auto eps = file.get_float(p + "attention.layer_norm_rms_epsilon");
    if (!theta || !eps) {
        return fail(!theta ? theta.error().message : eps.error().message);
    }
    c.rope_theta = *theta;
    c.rms_eps = static_cast<float>(*eps);
    if (file.find(p + "attention.value_length") != nullptr &&
        file.get_uint(p + "attention.value_length") != c.head_dim) {
        return fail("keys and values of different sizes are not supported");
    }
    if (c.heads % c.kv_heads != 0 || c.head_dim % 2 != 0 || c.head_dim > 256) {
        return fail("unsupported head layout: " + std::to_string(c.heads) + " query heads, " +
                    std::to_string(c.kv_heads) + " KV heads of size " + std::to_string(c.head_dim));
    }
    return c;
}

std::expected<Model, Error> Model::load(const gguf::File& file, std::size_t max_positions) {
    Model m;
    auto config = Config::read(file);
    if (!config) {
        return std::unexpected(config.error());
    }
    m.config_ = std::move(*config);
    const Config& c = m.config_;
    const Tensors t(file);

    std::string problem;
    // Keeps the first error and carries on, so one call reports the first missing or bad tensor.
    auto take = [&]<typename T>(std::expected<T, Error> result) -> T {
        if (!result) {
            if (problem.empty()) {
                problem = result.error().message;
            }
            return T{};
        }
        return std::move(*result);
    };
    m.embed_ = take(t.matrix("token_embd.weight", c.vocab, c.hidden));
    // Tied embeddings: without an output matrix, the embedding matrix is the output.
    m.output_ = file.tensor("output.weight") != nullptr ? take(t.matrix("output.weight", c.vocab, c.hidden))
                                                        : m.embed_;
    m.output_norm_ = take(t.vector("output_norm.weight", c.hidden));
    const std::size_t q_size = c.heads * c.head_dim;
    const std::size_t kv_size = c.kv_heads * c.head_dim;
    for (std::size_t i = 0; i < c.layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        Layer layer;
        layer.attn_norm = take(t.vector(b + "attn_norm.weight", c.hidden));
        layer.q_norm = take(t.vector(b + "attn_q_norm.weight", c.head_dim));
        layer.k_norm = take(t.vector(b + "attn_k_norm.weight", c.head_dim));
        layer.ffn_norm = take(t.vector(b + "ffn_norm.weight", c.hidden));
        layer.q = take(t.matrix(b + "attn_q.weight", q_size, c.hidden));
        layer.k = take(t.matrix(b + "attn_k.weight", kv_size, c.hidden));
        layer.v = take(t.matrix(b + "attn_v.weight", kv_size, c.hidden));
        layer.o = take(t.matrix(b + "attn_output.weight", c.hidden, q_size));
        layer.gate = take(t.matrix(b + "ffn_gate.weight", c.ffn, c.hidden));
        layer.up = take(t.matrix(b + "ffn_up.weight", c.ffn, c.hidden));
        layer.down = take(t.matrix(b + "ffn_down.weight", c.hidden, c.ffn));
        m.layers_.push_back(std::move(layer));
    }
    if (!problem.empty()) {
        return fail(problem);
    }
    m.rope_ = kernels::RopeTable::make(c.head_dim, max_positions, c.rope_theta);
    return m;
}

Scratch Model::make_scratch(kernels::ThreadPool* pool) const {
    const Config& c = config_;
    Scratch s;
    s.pool = pool;
    s.x.resize(c.hidden);
    s.h.resize(c.hidden);
    s.q.resize(c.heads * c.head_dim);
    s.k.resize(c.kv_heads * c.head_dim);
    s.v.resize(c.kv_heads * c.head_dim);
    s.attn.resize(c.heads * c.head_dim);
    s.out.resize(c.hidden);
    s.gate.resize(c.ffn);
    s.up.resize(c.ffn);
    // Big enough for the widest activation row in the most compact-blocked format.
    const std::size_t widest = std::max({c.hidden, c.ffn, c.heads * c.head_dim});
    s.quantized.resize(std::max(kernels::quantized_bytes(kernels::ActivationFormat::q8_0, widest),
                                kernels::quantized_bytes(kernels::ActivationFormat::q8_k, widest)));
    return s;
}

void Model::matvec(const kernels::Matrix& w, std::span<const float> x, std::span<float> y,
                   Scratch& scratch) const {
    const auto format = kernels::activation_format(w.type);
    kernels::quantize_activations(format, x, scratch.quantized);
    const std::byte* xq = scratch.quantized.data();
    if (scratch.pool == nullptr) {
        kernels::matvec_rows(w, x.data(), xq, y.data(), 0, w.rows);
        return;
    }
    // Rows are independent and each is one whole dot product, so any split gives the same bits.
    constexpr std::size_t kRowsPerPart = 16;
    scratch.pool->run(
        w.rows,
        [&](std::size_t begin, std::size_t end) {
            kernels::matvec_rows(w, x.data(), xq, y.data(), begin, end);
        },
        kRowsPerPart);
}

template <typename T>
void Model::attend(const KvCache& cache, const Sequence& sequence, std::size_t layer, std::size_t position,
                   Scratch& scratch) const {
    const Config& c = config_;
    const std::size_t group = c.heads / c.kv_heads;
    const float scale = 1.0F / std::sqrt(static_cast<float>(c.head_dim));
    const std::size_t n_blocks = position / kBlockTokens + 1;
    // Every KV head's chunks first (pointer arithmetic only), then the heads in parallel.
    auto& chunks = [&]() -> std::vector<kernels::KvChunk<T>>& {
        if constexpr (std::is_same_v<T, float>) {
            return scratch.chunks_f32;
        } else {
            return scratch.chunks_f16;
        }
    }();
    chunks.resize(c.kv_heads * n_blocks);
    for (std::size_t kvh = 0; kvh < c.kv_heads; ++kvh) {
        for (std::size_t b = 0; b < n_blocks; ++b) {
            const std::uint32_t block = sequence.blocks[b];
            const std::size_t count = b + 1 < n_blocks ? kBlockTokens : position % kBlockTokens + 1;
            chunks[kvh * n_blocks + b] = {cache.keys<T>(block, layer, kvh),
                                          cache.values<T>(block, layer, kvh), count};
        }
    }
    // Each query head is one independent online softmax over its KV head's chunks.
    auto heads = [&](std::size_t begin, std::size_t end) {
        for (std::size_t head = begin; head < end; ++head) {
            const std::size_t kvh = head / group;
            const std::span<const float> q(scratch.q.data() + head * c.head_dim, c.head_dim);
            const std::span<float> out(scratch.attn.data() + head * c.head_dim, c.head_dim);
            kernels::attention<T>(q, std::span(chunks).subspan(kvh * n_blocks, n_blocks), cache.row_stride(),
                                  scale, out);
        }
    };
    if (scratch.pool == nullptr) {
        heads(0, c.heads);
    } else {
        scratch.pool->run(c.heads, heads);
    }
}

void Model::forward_token(KvCache& cache, const Sequence& sequence, std::size_t position, std::int32_t token,
                          float* logits, Scratch& s, const ResidualHook& hook, const Editor* editor,
                          std::size_t layers) const {
    const Config& c = config_;
    const std::size_t d = c.head_dim;
    kernels::dequantize_row(
        embed_.type,
        embed_.data + static_cast<std::size_t>(token) * kernels::row_bytes(embed_.type, c.hidden), s.x);

    for (std::size_t l = 0; l < layers; ++l) {
        const Layer& layer = layers_[l];
        // Attention: norm, project, per-head norm and rotation, store keys and values, attend.
        kernels::rms_norm(s.x, layer.attn_norm, c.rms_eps, s.h);
        matvec(layer.q, s.h, s.q, s);
        matvec(layer.k, s.h, s.k, s);
        matvec(layer.v, s.h, s.v, s);
        for (std::size_t head = 0; head < c.heads; ++head) {
            const std::span<float> q(s.q.data() + head * d, d);
            kernels::rms_norm(q, layer.q_norm, c.rms_eps, q);
            kernels::rope_neox(q, rope_, position);
        }
        for (std::size_t head = 0; head < c.kv_heads; ++head) {
            const std::span<float> k(s.k.data() + head * d, d);
            kernels::rms_norm(k, layer.k_norm, c.rms_eps, k);
            kernels::rope_neox(k, rope_, position);
        }
        cache.write(sequence.blocks[position / kBlockTokens], l, position % kBlockTokens, s.k.data(),
                    s.v.data());
        if (cache.type() == KvType::f32) {
            attend<float>(cache, sequence, l, position, s);
        } else {
            attend<std::uint16_t>(cache, sequence, l, position, s);
        }
        matvec(layer.o, s.attn, s.out, s);
        for (std::size_t i = 0; i < c.hidden; ++i) {
            s.x[i] += s.out[i];
        }

        // MLP: norm, then down(silu(gate(h)) * up(h)).
        kernels::rms_norm(s.x, layer.ffn_norm, c.rms_eps, s.h);
        matvec(layer.gate, s.h, s.gate, s);
        matvec(layer.up, s.h, s.up, s);
        for (std::size_t i = 0; i < c.ffn; ++i) {
            s.gate[i] = kernels::silu(s.gate[i]) * s.up[i];
        }
        if (editor != nullptr && editor->edits(l, Site::mlp_post)) {
            editor->edit(l, Site::mlp_post, position, s.gate);
        }
        matvec(layer.down, s.gate, s.out, s);
        for (std::size_t i = 0; i < c.hidden; ++i) {
            s.x[i] += s.out[i];
        }
        if (editor != nullptr && editor->edits(l, Site::resid_post)) {
            editor->edit(l, Site::resid_post, position, s.x);
        }
        if (hook) {
            hook(l, position, s.x);
        }
    }

    if (logits != nullptr && layers == c.layers) {
        kernels::rms_norm(s.x, output_norm_, c.rms_eps, s.h);
        matvec(output_, s.h, std::span<float>(logits, c.vocab), s);
    }
}

std::expected<void, Error> Model::forward(KvCache& cache, Sequence& sequence,
                                          std::span<const std::int32_t> tokens, std::span<float> logits,
                                          Scratch& scratch, const ResidualHook& hook, const Editor* editor,
                                          std::size_t layers) const {
    const std::size_t vocab = config_.vocab;
    if (layers > config_.layers) {
        return fail("can't run " + std::to_string(layers) + " layers of " + std::to_string(config_.layers));
    }
    if (layers == 0) {
        layers = config_.layers;
    }
    const bool every_token = logits.size() == tokens.size() * vocab;
    if (!every_token && logits.size() != vocab) {
        return fail("logits must hold vocab floats for the last token, or vocab for every token");
    }
    if (sequence.length + tokens.size() > rope_.positions) {
        return fail("sequence of " + std::to_string(sequence.length + tokens.size()) +
                    " positions is longer than " + std::to_string(rope_.positions));
    }
    for (std::int32_t token : tokens) {
        if (token < 0 || static_cast<std::size_t>(token) >= vocab) {
            return fail("token id " + std::to_string(token) + " is outside the vocabulary");
        }
    }
    // Take every block the new tokens need before running any of them, so running out of cache
    // leaves the sequence as it was.
    const std::size_t needed = (sequence.length + tokens.size() + kBlockTokens - 1) / kBlockTokens;
    std::vector<std::uint32_t> taken;
    while (sequence.blocks.size() + taken.size() < needed) {
        auto block = cache.allocate();
        if (!block) {
            for (std::uint32_t b : taken) {
                cache.release(b);
            }
            return fail("the KV cache is full");
        }
        taken.push_back(*block);
    }
    sequence.blocks.insert(sequence.blocks.end(), taken.begin(), taken.end());

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const bool last = i + 1 == tokens.size();
        float* out = every_token ? logits.data() + i * vocab : (last ? logits.data() : nullptr);
        forward_token(cache, sequence, sequence.length, tokens[i], out, scratch, hook, editor, layers);
        ++sequence.length;
    }
    return {};
}

}  // namespace tunvord::model
