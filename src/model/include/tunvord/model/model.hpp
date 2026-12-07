#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "tunvord/gguf/gguf.hpp"
#include "tunvord/kernels/kernels.hpp"
#include "tunvord/kernels/thread_pool.hpp"
#include "tunvord/model/kv_cache.hpp"

// The decoder: a Qwen3-shaped transformer read from a GGUF file. Each block is pre-norm
// attention with grouped-query heads, per-head RMSNorm on queries and keys, and NEOX rotary
// embeddings, then a SwiGLU MLP; the output matrix may be tied to the embeddings.
//
// Weights are views into the mapped file; only the small norm vectors are copied to float.
// The forward pass runs one token at a time through every layer, so a token's result is the
// same whether it arrives alone or in a long prompt.
namespace tunvord::model {

struct Error {
    std::string message;
};

struct Config {
    std::string architecture;
    std::size_t vocab = 0;
    std::size_t hidden = 0;
    std::size_t ffn = 0;
    std::size_t layers = 0;
    std::size_t heads = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;
    std::size_t context = 0;
    double rope_theta = 0;
    float rms_eps = 0;

    [[nodiscard]] static std::expected<Config, Error> read(const gguf::File& file);
};

struct Layer {
    std::vector<float> attn_norm;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<float> ffn_norm;
    kernels::Matrix q;
    kernels::Matrix k;
    kernels::Matrix v;
    kernels::Matrix o;
    kernels::Matrix gate;
    kernels::Matrix up;
    kernels::Matrix down;
};

// Called with the residual stream of each token after each layer (hook site
// blocks.{layer}.hook_resid_post), for tests and, later, the observe layer.
using ResidualHook =
    std::function<void(std::size_t layer, std::size_t position, std::span<const float> residual)>;

// The sites an Editor can change, named as hook sites:
// resid_post is blocks.{layer}.hook_resid_post, the residual stream after the layer;
// mlp_post is blocks.{layer}.mlp.hook_post, the MLP's neurons after activation and gate (the input
// to the down projection).
enum class Site : std::uint8_t { resid_post, mlp_post };

// The write path's view of a forward pass. The model asks edits() at each site of each layer and,
// if it says yes, passes the values to edit(), which may change them in place. Editing runs
// before the ResidualHook, so readers see what the model goes on to use.
class Editor {
  public:
    Editor() = default;
    Editor(const Editor&) = delete;
    Editor& operator=(const Editor&) = delete;
    Editor(Editor&&) = delete;
    Editor& operator=(Editor&&) = delete;
    virtual ~Editor() = default;

    [[nodiscard]] virtual bool edits(std::size_t layer, Site site) const noexcept = 0;
    virtual void edit(std::size_t layer, Site site, std::size_t position, std::span<float> values) const = 0;
};

// Per-request working memory, allocated once and reused for every token, and the threads the
// request's matrix products and attention heads are split over (none: the caller's thread only).
struct Scratch {
    std::vector<float> x, h, q, k, v, attn, out, gate, up;
    std::vector<std::byte> quantized;
    std::vector<kernels::KvChunk<float>> chunks_f32;  // per KV head, its blocks in order
    std::vector<kernels::KvChunk<std::uint16_t>> chunks_f16;
    kernels::ThreadPool* pool = nullptr;
};

class Model {
  public:
    // Reads the config and finds every tensor, checking names, shapes and that the architecture
    // is one tunvord runs. `file` must outlive the Model.
    [[nodiscard]] static std::expected<Model, Error> load(const gguf::File& file, std::size_t max_positions);

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] KvShape kv_shape() const noexcept {
        return {config_.layers, config_.kv_heads, config_.head_dim};
    }
    [[nodiscard]] Scratch make_scratch(kernels::ThreadPool* pool = nullptr) const;

    // Runs `tokens` at positions sequence.length onwards, storing their keys and values in the
    // sequence's blocks (taking new blocks from the cache as needed). Writes vocab logits for
    // each token to `logits` if it holds tokens.size() * vocab floats, or for the last token only
    // if it holds vocab floats. With `layers` above 0 and below the model's, it runs only the
    // first `layers` layers and writes no logits: the later layers' keys and values are left
    // unwritten, so the sequence can't be continued. For reading hidden states only.
    [[nodiscard]] std::expected<void, Error> forward(KvCache& cache, Sequence& sequence,
                                                     std::span<const std::int32_t> tokens,
                                                     std::span<float> logits, Scratch& scratch,
                                                     const ResidualHook& hook = {},
                                                     const Editor* editor = nullptr,
                                                     std::size_t layers = 0) const;

  private:
    Model() = default;
    void forward_token(KvCache& cache, const Sequence& sequence, std::size_t position, std::int32_t token,
                       float* logits, Scratch& scratch, const ResidualHook& hook, const Editor* editor,
                       std::size_t layers) const;
    void matvec(const kernels::Matrix& w, std::span<const float> x, std::span<float> y,
                Scratch& scratch) const;
    template <typename T>
    void attend(const KvCache& cache, const Sequence& sequence, std::size_t layer, std::size_t position,
                Scratch& scratch) const;

    Config config_;
    kernels::Matrix embed_;
    kernels::Matrix output_;
    std::vector<float> output_norm_;
    std::vector<Layer> layers_;
    kernels::RopeTable rope_;
};

}  // namespace tunvord::model
