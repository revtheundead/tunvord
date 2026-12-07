#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "tunvord/model/model.hpp"

// The write path: ops at named hook sites, their schedules, the per-request pipeline that runs
// them, and behaviour files that save them. `observe` only reads; every change to a forward pass
// goes through here.
//
// An op is a class with a name, the sites it writes, a schedule and its parameters. A request's
// behaviour is an ordered list of ops: they run in that order, so at one site a later op sees what
// an earlier one wrote. A behaviour file is safetensors with a JSON manifest; files are untrusted
// input, so every field, shape and size is checked, and anything unknown is refused.
namespace tunvord::intervene {

using Json = nlohmann::ordered_json;

struct Error {
    std::string message;
};

// The part of a request a position belongs to. `generated` is thinking and answer together; `all`
// is every position, prompt included, counted from the first.
enum class Segment : std::uint8_t { prompt, thinking, answer, generated, all };
[[nodiscard]] std::string_view to_string(Segment segment) noexcept;
[[nodiscard]] std::optional<Segment> parse_segment(std::string_view name) noexcept;

// When an op applies: positions in its segment, from `begin` to `end` (relative to the segment's
// first token; no end means to the segment's end), every `every_n`th of those, and of those a
// `fraction` picked by a counter-based generator seeded with `seed`, so the same schedule always
// picks the same positions.
struct Schedule {
    Segment segment = Segment::generated;
    std::size_t begin = 0;
    std::optional<std::size_t> end;
    std::size_t every_n = 1;
    double fraction = 1.0;
    std::uint64_t seed = 0;

    // `offset` is the position relative to the segment's first token.
    [[nodiscard]] bool selects(std::size_t offset) const noexcept;
    [[nodiscard]] Json to_json() const;
    [[nodiscard]] static std::expected<Schedule, Error> from_json(const Json& json);
};

// blocks.{layer}.hook_resid_post or blocks.{layer}.mlp.hook_post.
struct HookSite {
    std::size_t layer = 0;
    model::Site site = model::Site::resid_post;

    [[nodiscard]] std::string name() const;
    [[nodiscard]] static std::expected<HookSite, Error> parse(std::string_view name);
    auto operator<=>(const HookSite&) const = default;
};

// What a behaviour is checked against when it loads.
struct Target {
    std::string base_model;  // the model's name from its file: general.basename and size_label, as Qwen3-1.7B
    std::string model_sha256;  // the served file's
    std::size_t layers = 0;
    std::size_t hidden = 0;
    std::size_t ffn = 0;
};

class Op {
  public:
    Op() = default;
    Op(const Op&) = delete;
    Op& operator=(const Op&) = delete;
    Op(Op&&) = delete;
    Op& operator=(Op&&) = delete;
    virtual ~Op() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    // Every site it writes. An op may write several layers (a neuron group).
    [[nodiscard]] virtual std::vector<HookSite> sites() const = 0;
    // Changes one position's values at one of its sites. `offset` is the position relative to the
    // first token of the schedule's segment.
    virtual void apply(const HookSite& at, std::size_t offset, std::span<float> values) const = 0;
    // Its parameters and tensors, as a manifest names them.
    [[nodiscard]] virtual Json params() const = 0;
    [[nodiscard]] virtual std::map<std::string, std::vector<float>> tensors() const = 0;

    Schedule schedule;
};

// Op 1, "concept": adds strength * norm * direction to the residual stream after one layer.
// The direction is stored as a unit vector; norm is the layer's median residual norm over
// non-sink tokens, so a strength means the same at every layer and on every model.
class ConceptOp final : public Op {
  public:
    ConceptOp(std::size_t layer, std::vector<float> direction, float norm, float strength);
    [[nodiscard]] std::string_view name() const noexcept override { return "concept"; }
    [[nodiscard]] std::vector<HookSite> sites() const override;
    void apply(const HookSite& at, std::size_t offset, std::span<float> values) const override;
    [[nodiscard]] Json params() const override;
    [[nodiscard]] std::map<std::string, std::vector<float>> tensors() const override;

  private:
    std::size_t layer_;
    std::vector<float> direction_;
    float norm_;
    float strength_;
};

// Op 2, "neurons": changes chosen MLP neurons (mlp.hook_post) in any layers.
//   off:     x = 0
//   clamp:   x = strength
//   amplify: x = x * strength
//   add:     x = x + strength * delta, delta being each neuron's own step (the difference of mean
//            activations it was chosen by)
class NeuronOp final : public Op {
  public:
    enum class Mode : std::uint8_t { off, clamp, amplify, add };
    struct Neuron {
        std::size_t layer = 0;
        std::size_t index = 0;
        float delta = 1;
    };
    NeuronOp(std::vector<Neuron> neurons, Mode mode, float strength);
    [[nodiscard]] std::string_view name() const noexcept override { return "neurons"; }
    [[nodiscard]] std::vector<HookSite> sites() const override;
    void apply(const HookSite& at, std::size_t offset, std::span<float> values) const override;
    [[nodiscard]] Json params() const override;
    [[nodiscard]] std::map<std::string, std::vector<float>> tensors() const override { return {}; }

  private:
    std::vector<Neuron> neurons_;  // sorted by layer
    Mode mode_;
    float strength_;
};

// Op 3, "transplant": blends a source prompt's residual stream into a span of this prompt after
// one layer: x = (1 - alpha) x + alpha source, row by row. The schedule is the prompt span it
// writes, so it always edits prompt positions.
class TransplantOp final : public Op {
  public:
    // `source` holds rows of `hidden` floats, one per position of the span starting at `begin`.
    TransplantOp(std::size_t layer, std::size_t begin, std::vector<float> source, std::size_t hidden,
                 float alpha, Json about = Json::object());
    [[nodiscard]] std::string_view name() const noexcept override { return "transplant"; }
    [[nodiscard]] std::vector<HookSite> sites() const override;
    void apply(const HookSite& at, std::size_t offset, std::span<float> values) const override;
    [[nodiscard]] Json params() const override;
    [[nodiscard]] std::map<std::string, std::vector<float>> tensors() const override;

  private:
    std::size_t layer_;
    std::vector<float> source_;
    std::size_t hidden_;
    float alpha_;
    Json about_;  // the source and target text, for people reading the file
};

// Op "vector": adds scale * vector to the residual stream after one layer. The vector is stored as
// given, not normalised: it carries one layer of a llama.cpp control vector.
class VectorOp final : public Op {
  public:
    VectorOp(std::size_t layer, std::vector<float> vector, float scale);
    [[nodiscard]] std::string_view name() const noexcept override { return "vector"; }
    [[nodiscard]] std::vector<HookSite> sites() const override;
    void apply(const HookSite& at, std::size_t offset, std::span<float> values) const override;
    [[nodiscard]] Json params() const override;
    [[nodiscard]] std::map<std::string, std::vector<float>> tensors() const override;

  private:
    std::size_t layer_;
    std::vector<float> vector_;
    float scale_;
};

// Resolves a manifest's tensor reference that isn't inline (a string, such as "sha256:..."):
// the values, or nothing if it's unknown.
using TensorLookup = std::function<std::optional<std::vector<float>>(std::string_view ref)>;

// A named, ordered list of ops, with what they were made for.
struct Behaviour {
    std::string name;
    std::string base_model;
    std::string model_sha256;
    Json provenance = Json::object();
    Json ui = Json::object();
    std::vector<std::shared_ptr<const Op>> ops;

    // The hook sites its ops write, by name, sorted.
    [[nodiscard]] std::vector<std::string> hooks() const;
    // True if any op's schedule includes prompt positions.
    [[nodiscard]] bool edits_prompt() const;
    // The manifest. With inline tensors, each tensor is a JSON array; otherwise each names its
    // safetensors entry ("ops.{i}.{name}").
    [[nodiscard]] Json manifest(bool inline_tensors) const;
    // The bytes a hash of the behaviour covers: the op list with every tensor, in a fixed form.
    [[nodiscard]] std::string canonical() const;
    // Its tensors by the names manifest(false) gives them, for a behaviour file (the server writes
    // safetensors with the manifest in its metadata).
    [[nodiscard]] std::map<std::string, std::vector<float>> named_tensors() const;
};

struct Loaded {
    Behaviour behaviour;
    std::vector<std::string> warnings;  // a different file of the same base model, say
};

// Limits on untrusted behaviours.
inline constexpr std::size_t kMaxOps = 64;
inline constexpr std::size_t kMaxManifestBytes = 1 << 20;
inline constexpr std::size_t kMaxFileBytes = 256U << 20;
inline constexpr std::string_view kSchemaVersion = "1.1";
inline constexpr std::size_t kMaxNeurons = 4096;
inline constexpr std::size_t kMaxTransplantRows = 512;

// A manifest from a request, its tensors inline or looked up. Checked against the model.
[[nodiscard]] std::expected<Loaded, Error> from_manifest(const Json& manifest, const Target& target,
                                                         const TensorLookup& lookup = {});

// The ops' write path for one request. The engine says where each segment starts as tokens
// arrive; the model asks it at each site.
class Pipeline final : public model::Editor {
  public:
    Pipeline(std::vector<std::shared_ptr<const Op>> ops, std::size_t layers);

    [[nodiscard]] bool edits(std::size_t layer, model::Site site) const noexcept override;
    void edit(std::size_t layer, model::Site site, std::size_t position,
              std::span<float> values) const override;

    // The tokens from `position` on belong to `segment` (prompt, thinking or answer).
    void enter(Segment segment, std::size_t position) noexcept;

  private:
    [[nodiscard]] std::optional<std::size_t> offset(Segment wanted, std::size_t position) const noexcept;

    std::vector<std::shared_ptr<const Op>> ops_;
    // For each layer and site, the ops writing it, in order.
    std::vector<std::array<std::vector<std::size_t>, 2>> by_site_;
    Segment current_ = Segment::prompt;
    std::optional<std::size_t> generated_start_;
    std::optional<std::size_t> thinking_start_;
    std::optional<std::size_t> answer_start_;
};

}  // namespace tunvord::intervene
