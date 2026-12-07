#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tunvord/intervene/control_vector.hpp"
#include "tunvord/intervene/intervene.hpp"
#include "tunvord/runtime/engine.hpp"
#include "tunvord/server/api.hpp"

// The server's side of ops (internal to the server library): checking a request's behaviour
// against the model, the store of tensors and behaviour files it refers to by sha256, computing
// concept directions and neuron rankings from examples, preparing a transplant's source rows,
// and the per-model defaults the Playground starts from.
namespace tunvord::server {

// What a request runs with when it carries a behaviour.
struct Resolved {
    std::shared_ptr<intervene::Pipeline> pipeline;
    // For the reply, the stream, the audit record and the viewer: sha256, name, op count,
    // whether prompt positions are edited, and any load warnings.
    Json summary;
    bool edits_prompt = false;
};

// How a llama.cpp control vector is applied: its scale and layer range, as llama.cpp's
// --control-vector-scaled and --control-vector-layer-range take them.
struct VectorOptions {
    float scale = 1.0F;
    intervene::LayerRange layers;
    std::string name;
};

class Behaviours {
  public:
    // `concept_cache`, when not empty, is a directory where built concepts are kept per model file
    // (by its SHA-256), so a restart doesn't rebuild them. If the engine doesn't know the file's
    // hash, `model_file` is hashed in the background.
    Behaviours(runtime::Engine& engine, bool default_thinking, std::filesystem::path concept_cache = {},
               const std::filesystem::path& model_file = {});

    // A request's tunvord.behaviour: a manifest (tensors inline or by "sha256:...") or the sha256
    // of a behaviour file the server holds.
    [[nodiscard]] std::expected<Resolved, ApiError> resolve(const Json& behaviour) const;

    // POST /v1/tunvord/concepts: {examples, twins, layer?} to a direction and a neuron ranking.
    // `progress`, if given, hears (sentences done, sentences in all) as each one is read.
    using Progress = std::function<void(std::size_t done, std::size_t of)>;
    [[nodiscard]] std::expected<Json, ApiError> concept_from(const Json& body, const Progress& progress = {});
    // POST /v1/tunvord/transplants: {source, messages, layer?, source_span?, target_span?,
    // enable_thinking?} to the source rows and the alignment.
    [[nodiscard]] std::expected<Json, ApiError> transplant_from(const Json& body);
    // POST /v1/tunvord/behaviours: a behaviour file (safetensors), a manifest (JSON) or a llama.cpp
    // control vector (GGUF). Stored; the answer is its sha256 and manifest.
    [[nodiscard]] std::expected<Json, ApiError> upload(std::string_view body, bool json,
                                                       const VectorOptions& vector = {});
    // GET /v1/tunvord/behaviours/{sha256}: the file.
    [[nodiscard]] std::optional<std::string> download(std::string_view sha256) const;
    // GET /v1/tunvord/behaviours/{sha256}?format=gguf: the same behaviour as a llama.cpp control
    // vector, when it has that form, with what llama.cpp would apply differently.
    struct Vector {
        std::string bytes;
        std::vector<std::string> warnings;
    };
    [[nodiscard]] std::expected<Vector, ApiError> control_vector(std::string_view sha256) const;
    // GET /v1/tunvord/ops: the model, its sites, the ops and their defaults.
    [[nodiscard]] Json about() const;

    // The target behaviours are checked against.
    [[nodiscard]] const intervene::Target& target() const noexcept { return target_; }

  private:
    [[nodiscard]] std::expected<intervene::Loaded, ApiError> load_file(std::string_view body) const;
    // Bounded stores, oldest out first.
    std::string put_tensor(std::vector<float> values);
    [[nodiscard]] std::optional<std::vector<float>> tensor(std::string_view ref) const;
    std::string put_file(std::string bytes);

    runtime::Engine& engine_;
    bool default_thinking_;
    intervene::Target target_;

    mutable std::mutex mutex_;
    std::map<std::string, std::vector<float>, std::less<>> tensors_;
    std::list<std::string> tensor_order_;
    std::size_t tensor_bytes_ = 0;
    std::map<std::string, std::string, std::less<>> files_;
    std::list<std::string> file_order_;
    std::size_t file_bytes_ = 0;
    std::map<std::string, Json, std::less<>> concepts_;  // by examples, twins and layer
    // The cache's folder for this model file: empty when there is none.
    [[nodiscard]] std::filesystem::path concept_dir() const;
    std::filesystem::path concept_cache_;   // empty: kept in memory only
    std::shared_future<std::string> hash_;  // the model file's SHA-256, or "" if it couldn't be read
};

}  // namespace tunvord::server
