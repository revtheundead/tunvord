#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "tunvord/model/model.hpp"
#include "tunvord/observe/safetensors.hpp"

// The one place hidden states leave the model. A consumer says which layers it reads; an
// Observer gives it those, for one request, and costs one branch per layer it doesn't read.
// Consumers only read: changing hidden states is another library's job.
namespace tunvord::observe {

class Consumer {
  public:
    Consumer() = default;
    Consumer(const Consumer&) = delete;
    Consumer& operator=(const Consumer&) = delete;
    Consumer(Consumer&&) = delete;
    Consumer& operator=(Consumer&&) = delete;
    virtual ~Consumer() = default;

    // The layers whose residual stream (hook site blocks.{layer}.hook_resid_post) it reads.
    [[nodiscard]] virtual std::vector<std::size_t> layers() const = 0;
    // One token's residual stream after `layer`. Positions come in order.
    virtual void residual(std::size_t layer, std::size_t position, std::span<const float> values) = 0;
    // Forgets every position from `position` on: those tokens were provisional and dropped.
    virtual void rollback(std::size_t position) = 0;
};

class Observer {
  public:
    explicit Observer(std::size_t model_layers = 0) : by_layer_(model_layers) {}

    // A consumer of layers the model doesn't have never hears about them.
    void add(std::shared_ptr<Consumer> consumer);
    // The model's hook, or an empty one when nothing is listening. Valid while this Observer is.
    [[nodiscard]] model::ResidualHook hook() const;
    void rollback(std::size_t position) const;

  private:
    std::vector<std::shared_ptr<Consumer>> consumers_;
    std::vector<std::vector<Consumer*>> by_layer_;
};

// Keeps whole residual vectors of chosen layers, for exporting activations.
class ResidualCapture final : public Consumer {
  public:
    ResidualCapture(std::vector<std::size_t> layers, std::size_t hidden);

    [[nodiscard]] std::vector<std::size_t> layers() const override { return layers_; }
    void residual(std::size_t layer, std::size_t position, std::span<const float> values) override;
    void rollback(std::size_t position) override;

    // values(i): layers()[i]'s residuals, [position][hidden].
    [[nodiscard]] std::span<const float> values(std::size_t i) const { return values_.at(i); }

  private:
    std::vector<std::size_t> layers_;
    std::size_t hidden_;
    std::vector<std::vector<float>> values_;
};

}  // namespace tunvord::observe
