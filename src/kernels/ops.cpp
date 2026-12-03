// Vector operations: RMSNorm, rotary embeddings and attention.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>

#include "tables.hpp"
#include "tunvord/kernels/kernels.hpp"

namespace tunvord::kernels {

namespace {

// The largest head size attention supports, so its running output fits on the stack.
constexpr std::size_t kMaxHeadDim = 256;

float load(const float* p, std::size_t i) { return p[i]; }
float load(const std::uint16_t* p, std::size_t i) { return f16_to_f32(p[i]); }

AttentionDot<float> dot_of(const Table& t, const float* /*type*/) { return t.dot_f32; }
AttentionDot<std::uint16_t> dot_of(const Table& t, const std::uint16_t* /*type*/) { return t.dot_f16; }
AttentionAdd<float> add_of(const Table& t, const float* /*type*/) { return t.add_f32; }
AttentionAdd<std::uint16_t> add_of(const Table& t, const std::uint16_t* /*type*/) { return t.add_f16; }

}  // namespace

template <typename T>
float attention_dot(const float* q, const T* k, std::size_t n) {
    Partials p{};
    for (std::size_t i = 0; i < n; ++i) {
        float& partial = p[i % kPartials];
        partial = std::fma(q[i], load(k, i), partial);
    }
    return combine_partials(p);
}

template <typename T>
void attention_add(float weight, const T* v, float* acc, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        acc[i] = std::fma(weight, load(v, i), acc[i]);
    }
}

template float attention_dot<float>(const float*, const float*, std::size_t);
template float attention_dot<std::uint16_t>(const float*, const std::uint16_t*, std::size_t);
template void attention_add<float>(float, const float*, float*, std::size_t);
template void attention_add<std::uint16_t>(float, const std::uint16_t*, float*, std::size_t);

float dot(std::span<const float> a, std::span<const float> b) {
    assert(a.size() == b.size());
    return active_table().dot_f32(a.data(), b.data(), a.size());
}

void rms_norm(std::span<const float> x, std::span<const float> weight, float eps, std::span<float> out) {
    Partials p{};
    for (std::size_t i = 0; i < x.size(); ++i) {
        float& partial = p[i % kPartials];
        partial = std::fma(x[i], x[i], partial);
    }
    const float mean = combine_partials(p) / static_cast<float>(x.size());
    const float scale = 1.0F / std::sqrt(mean + eps);
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = (x[i] * scale) * weight[i];
    }
}

RopeTable RopeTable::make(std::size_t head_dim, std::size_t positions, double theta) {
    RopeTable table{.head_dim = head_dim, .positions = positions, .cos = {}, .sin = {}};
    const std::size_t half = head_dim / 2;
    table.cos.resize(positions * half);
    table.sin.resize(positions * half);
    for (std::size_t i = 0; i < half; ++i) {
        const double frequency =
            std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
        for (std::size_t pos = 0; pos < positions; ++pos) {
            const double angle = static_cast<double>(pos) * frequency;
            table.cos[pos * half + i] = static_cast<float>(std::cos(angle));
            table.sin[pos * half + i] = static_cast<float>(std::sin(angle));
        }
    }
    return table;
}

void rope_neox(std::span<float> head, const RopeTable& table, std::size_t position) {
    const std::size_t half = head.size() / 2;
    const float* c = table.cos.data() + position * half;
    const float* s = table.sin.data() + position * half;
    for (std::size_t i = 0; i < half; ++i) {
        const float x0 = head[i];
        const float x1 = head[i + half];
        head[i] = std::fma(x0, c[i], -(x1 * s[i]));
        head[i + half] = std::fma(x0, s[i], x1 * c[i]);
    }
}

template <typename T>
void attention(std::span<const float> q, std::span<const KvChunk<T>> chunks, std::size_t stride, float scale,
               std::span<float> out) {
    const std::size_t d = q.size();
    assert(d <= kMaxHeadDim);
    std::array<float, kMaxHeadDim> acc{};
    std::array<float, kAttentionChunk> scores{};
    float running_max = -std::numeric_limits<float>::infinity();
    float sum = 0.0F;
    const Table& table = active_table();
    const AttentionDot<T> dot = dot_of(table, static_cast<const T*>(nullptr));
    const AttentionAdd<T> add = add_of(table, static_cast<const T*>(nullptr));

    for (const KvChunk<T>& chunk : chunks) {
        float chunk_max = -std::numeric_limits<float>::infinity();
        for (std::size_t j = 0; j < chunk.count; ++j) {
            scores[j] = dot(q.data(), chunk.keys + j * stride, d) * scale;
            chunk_max = std::max(chunk_max, scores[j]);
        }
        // Rescale what came before to the new maximum. Before the first chunk the old maximum is
        // -infinity, so the factor is exp(-infinity) = 0 and the zeros stay zeros.
        const float new_max = std::max(running_max, chunk_max);
        const float rescale = exp_f32(running_max - new_max);
        sum *= rescale;
        for (std::size_t i = 0; i < d; ++i) {
            acc[i] *= rescale;
        }
        for (std::size_t j = 0; j < chunk.count; ++j) {
            const float weight = exp_f32(scores[j] - new_max);
            sum += weight;
            const T* v = chunk.values + j * stride;
            add(weight, v, acc.data(), d);
        }
        running_max = new_max;
    }
    for (std::size_t i = 0; i < d; ++i) {
        out[i] = acc[i] / sum;
    }
}

template void attention<float>(std::span<const float>, std::span<const KvChunk<float>>, std::size_t, float,
                               std::span<float>);
template void attention<std::uint16_t>(std::span<const float>, std::span<const KvChunk<std::uint16_t>>,
                                       std::size_t, float, std::span<float>);

}  // namespace tunvord::kernels
