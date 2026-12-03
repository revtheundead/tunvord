#include "tunvord/observe/observe.hpp"

#include <algorithm>
#include <utility>

namespace tunvord::observe {

void Observer::add(std::shared_ptr<Consumer> consumer) {
    for (const std::size_t layer : consumer->layers()) {
        if (layer < by_layer_.size()) {
            by_layer_[layer].push_back(consumer.get());
        }
    }
    consumers_.push_back(std::move(consumer));
}

model::ResidualHook Observer::hook() const {
    if (consumers_.empty()) {
        return {};
    }
    return [this](std::size_t layer, std::size_t position, std::span<const float> values) {
        for (Consumer* c : by_layer_[layer]) {
            c->residual(layer, position, values);
        }
    };
}

void Observer::rollback(std::size_t position) const {
    for (const auto& c : consumers_) {
        c->rollback(position);
    }
}

ResidualCapture::ResidualCapture(std::vector<std::size_t> layers, std::size_t hidden)
    : layers_(std::move(layers)), hidden_(hidden), values_(layers_.size()) {}

void ResidualCapture::residual(std::size_t layer, std::size_t /*position*/, std::span<const float> values) {
    const auto i = static_cast<std::size_t>(std::ranges::find(layers_, layer) - layers_.begin());
    values_[i].insert(values_[i].end(), values.begin(), values.end());
}

void ResidualCapture::rollback(std::size_t position) {
    for (auto& v : values_) {
        v.resize(std::min(v.size(), position * hidden_));
    }
}

}  // namespace tunvord::observe
