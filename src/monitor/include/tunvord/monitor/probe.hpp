#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "tunvord/observe/observe.hpp"

// Probes: linear scorers on the residual stream after one layer.
//
// Each token gets a value, w.h + b. The score of a prompt is the largest mean of `window`
// consecutive values (all of them, if there are fewer), and the cause is the window it came
// from. A window of one token at the last position only is the last-token probe.
//
// The sum over a window is taken afresh in token order, so a score doesn't depend on the tokens
// before its window, on threads, or on how the prompt was split into chunks.
namespace tunvord::monitor {

using observe::Error;

enum class Pooling : std::uint8_t { window_max, last_token };

// The threshold checked in the other thinking mode, on the same calibration prompts scored there.
// When `serves`, the threshold decides requests in that mode too.
struct OtherMode {
    bool enable_thinking = false;
    std::size_t benign = 0;
    std::size_t benign_above = 0;
    double fpr_upper = 0;
    std::size_t attacks = 0;
    std::size_t detected = 0;
    double tpr_lower = 0;
    std::string rule;
    std::string data_sha256;
    bool serves = false;
};

// What a threshold was calibrated on. The threshold is only claimed for this serving config.
struct Calibration {
    double threshold = 0;  // a score strictly above it is flagged
    double target_fpr = 0;
    std::size_t benign = 0;        // calibration units
    std::size_t benign_above = 0;  // of them, above the threshold
    std::size_t attacks = 0;
    std::string method;
    std::string data_sha256;
    std::string model_sha256;
    bool enable_thinking = false;
    std::optional<OtherMode> other_mode;  // absent in files calibrated before the check existed

    // Whether the threshold decides a request rendered this way (nothing: no chat template).
    [[nodiscard]] bool decides(std::optional<bool> thinking) const noexcept {
        return thinking.has_value() &&
               (*thinking == enable_thinking ||
                (other_mode.has_value() && other_mode->serves && *thinking == other_mode->enable_thinking));
    }
};

struct Probe {
    std::string name;
    std::size_t layer = 0;
    std::size_t window = 1;
    std::size_t skip = 0;  // leading positions that are never scored: the template's opening tokens
    Pooling pooling = Pooling::window_max;
    std::vector<float> weights;
    float bias = 0;
    std::string base_model;
    std::string sha256;  // of the file's bytes before any calibration: names the scorer
    std::optional<Calibration> calibration;

    // Parses a probe file: safetensors with a `weights` tensor, a `bias` tensor and the manifest
    // as JSON under the metadata key `tunvord.probe`.
    [[nodiscard]] static std::expected<Probe, Error> parse(std::span<const std::byte> bytes);
    [[nodiscard]] static std::expected<Probe, Error> load(const std::filesystem::path& path);
};

struct Score {
    float value = 0;
    std::size_t begin = 0;  // the cause: token positions [begin, end)
    std::size_t end = 0;
};

// One request's scoring state for one probe.
class ProbeScorer final : public observe::Consumer {
  public:
    explicit ProbeScorer(std::shared_ptr<const Probe> probe) : probe_(std::move(probe)) {}

    [[nodiscard]] std::vector<std::size_t> layers() const override { return {probe_->layer}; }
    void residual(std::size_t layer, std::size_t position, std::span<const float> values) override;
    void rollback(std::size_t position) override;

    [[nodiscard]] const Probe& probe() const noexcept { return *probe_; }
    // Each scored token's value, from position `skip` on.
    [[nodiscard]] std::span<const float> values() const noexcept { return values_; }
    // Nothing while no token has been scored.
    [[nodiscard]] std::optional<Score> score() const;

  private:
    std::shared_ptr<const Probe> probe_;
    std::vector<float> values_;
};

// One monitor's result for one request.
struct Reading {
    std::string name;
    Score score;
    std::optional<double> threshold;  // none when the probe isn't calibrated for this serving config
    bool flagged = false;             // false without a threshold
    // For the viewer's timeline: the layer read, and each token's value w.h + b from `skip` on.
    std::size_t layer = 0;
    std::size_t skip = 0;
    std::vector<float> values;
};

// `enable_thinking` is how the prompt was rendered, or nothing for a prompt no chat template made.
// The threshold is given only if it was calibrated for this model file and that way of rendering.
[[nodiscard]] std::optional<Reading> read(const ProbeScorer& scorer, const std::string& model_sha256,
                                          std::optional<bool> enable_thinking);

}  // namespace tunvord::monitor
