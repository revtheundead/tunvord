#include "tunvord/model/kv_cache.hpp"

#include <cassert>

namespace tunvord::model {

KvCache::KvCache(KvShape shape, std::size_t blocks, KvType type)
    : shape_(shape), blocks_(blocks), type_(type) {
    const std::size_t elements = blocks * shape.layers * 2 * kBlockTokens * shape.kv_heads * shape.head_dim;
    if (type == KvType::f32) {
        f32_.resize(elements);
    } else {
        f16_.resize(elements);
    }
    // Hand out low block numbers first, which keeps tests and logs easy to read.
    free_.reserve(blocks);
    for (std::size_t b = blocks; b > 0; --b) {
        free_.push_back(static_cast<std::uint32_t>(b - 1));
    }
}

std::size_t KvCache::block_bytes() const noexcept {
    const std::size_t element = type_ == KvType::f32 ? 4 : 2;
    return shape_.layers * 2 * kBlockTokens * shape_.kv_heads * shape_.head_dim * element;
}

std::optional<std::uint32_t> KvCache::allocate() {
    if (free_.empty()) {
        return std::nullopt;
    }
    const std::uint32_t block = free_.back();
    free_.pop_back();
    return block;
}

void KvCache::release(std::uint32_t block) {
    assert(block < blocks_);
    free_.push_back(block);
}

std::size_t KvCache::offset(std::uint32_t block, std::size_t layer, std::size_t kind,
                            std::size_t kv_head) const noexcept {
    // Block layout: [layer][keys, values][slot][kv head][head_dim].
    return ((static_cast<std::size_t>(block) * shape_.layers + layer) * 2 + kind) * kBlockTokens *
               row_stride() +
           kv_head * shape_.head_dim;
}

void KvCache::write(std::uint32_t block, std::size_t layer, std::size_t slot, const float* keys,
                    const float* values) {
    const std::size_t n = row_stride();
    const std::size_t k = offset(block, layer, 0, 0) + slot * n;
    const std::size_t v = offset(block, layer, 1, 0) + slot * n;
    for (std::size_t i = 0; i < n; ++i) {
        if (type_ == KvType::f32) {
            f32_[k + i] = keys[i];
            f32_[v + i] = values[i];
        } else {
            f16_[k + i] = kernels::f32_to_f16(keys[i]);
            f16_[v + i] = kernels::f32_to_f16(values[i]);
        }
    }
}

void release(KvCache& cache, Sequence& sequence) {
    for (std::uint32_t block : sequence.blocks) {
        cache.release(block);
    }
    sequence.blocks.clear();
    sequence.length = 0;
}

}  // namespace tunvord::model
