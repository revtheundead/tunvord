#include "tunvord/observe/summaries.hpp"

#include <cmath>
#include <limits>
#include <numeric>

namespace tunvord::observe {

Summaries::Summaries(std::size_t layers) : layers_(layers) {}

std::vector<std::size_t> Summaries::layers() const {
    std::vector<std::size_t> all(layers_);
    std::iota(all.begin(), all.end(), std::size_t{0});
    return all;
}

void Summaries::residual(std::size_t layer, std::size_t position, std::span<const float> values) {
    double sum = 0;
    for (const float v : values) {
        sum += static_cast<double>(v) * v;
    }
    float update = std::numeric_limits<float>::quiet_NaN();
    auto& previous = previous_[position];
    if (layer > 0 && previous.size() == values.size()) {
        double d = 0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const double x = static_cast<double>(values[i]) - previous[i];
            d += x * x;
        }
        update = static_cast<float>(std::sqrt(d));
    }
    if (layer + 1 < layers_) {
        previous.assign(values.begin(), values.end());
    } else {
        previous_.erase(position);
    }

    const std::scoped_lock lock(mutex_);
    if (residual_.size() < (position + 1) * layers_) {
        residual_.resize((position + 1) * layers_, std::numeric_limits<float>::quiet_NaN());
        update_.resize((position + 1) * layers_, std::numeric_limits<float>::quiet_NaN());
        filled_.resize(position + 1, 0);
    }
    residual_[position * layers_ + layer] = static_cast<float>(std::sqrt(sum));
    update_[position * layers_ + layer] = update;
    ++filled_[position];
}

void Summaries::rollback(std::size_t position) {
    std::erase_if(previous_, [&](const auto& kv) { return kv.first >= position; });
    const std::scoped_lock lock(mutex_);
    if (position < filled_.size()) {
        residual_.resize(position * layers_);
        update_.resize(position * layers_);
        filled_.resize(position);
    }
}

Summaries::Snapshot Summaries::snapshot() const {
    const std::scoped_lock lock(mutex_);
    Snapshot s;
    s.layers = layers_;
    while (s.positions < filled_.size() && filled_[s.positions] >= layers_) {
        ++s.positions;
    }
    s.residual.assign(residual_.begin(),
                      residual_.begin() + static_cast<std::ptrdiff_t>(s.positions * layers_));
    s.update.assign(update_.begin(), update_.begin() + static_cast<std::ptrdiff_t>(s.positions * layers_));
    return s;
}

}  // namespace tunvord::observe
