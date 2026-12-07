#pragma once

#include <cstddef>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#include "tunvord/observe/observe.hpp"

// The summary capture level: per layer and token, the residual stream's L2 norm after the layer,
// and the L2 norm of what the layer added to it (the update). About two floats a cell, against
// the hidden size for a whole vector, so it can run on every request a viewer may look at.
//
// Layer 0's update needs the token's embedding, which isn't a hook site, so it is left unknown.
// The engine's thread writes; any thread may take a snapshot.
namespace tunvord::observe {

class Summaries final : public Consumer {
  public:
    explicit Summaries(std::size_t layers);

    [[nodiscard]] std::vector<std::size_t> layers() const override;
    void residual(std::size_t layer, std::size_t position, std::span<const float> values) override;
    void rollback(std::size_t position) override;

    struct Snapshot {
        std::size_t layers = 0;
        std::size_t positions = 0;    // positions with every layer read
        std::vector<float> residual;  // [position][layer]
        std::vector<float> update;    // [position][layer]; layer 0 is NaN
    };
    [[nodiscard]] Snapshot snapshot() const;

  private:
    std::size_t layers_;
    mutable std::mutex mutex_;
    std::vector<float> residual_;
    std::vector<float> update_;
    std::vector<std::size_t> filled_;  // layers read, per position
    // The previous layer's residual for positions whose last layer hasn't come yet.
    std::unordered_map<std::size_t, std::vector<float>> previous_;
};

}  // namespace tunvord::observe
