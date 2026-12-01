#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include "tunvord/kernels/kernels.hpp"

// The paged KV cache. Memory is one pool of KV blocks, allocated once. A KV block holds the keys
// and values of kBlockTokens consecutive tokens for every layer; a sequence owns its blocks
// through its block table, so a long sequence needs no contiguous memory and a finished one gives
// its blocks back. The block size equals the attention chunk, so attention reads one block per
// chunk and its result doesn't depend on how the blocks are laid out in the pool.
namespace tunvord::model {

inline constexpr std::size_t kBlockTokens = kernels::kAttentionChunk;

// Keys and values are stored as float, or as IEEE half (rounded to nearest even).
enum class KvType : std::uint8_t { f32, f16 };

struct KvShape {
    std::size_t layers = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;
};

class KvCache {
  public:
    KvCache(KvShape shape, std::size_t blocks, KvType type);

    [[nodiscard]] KvType type() const noexcept { return type_; }
    [[nodiscard]] const KvShape& shape() const noexcept { return shape_; }
    [[nodiscard]] std::size_t total_blocks() const noexcept { return blocks_; }
    [[nodiscard]] std::size_t free_blocks() const noexcept { return free_.size(); }
    // Bytes one block takes: every layer's keys and values for kBlockTokens tokens.
    [[nodiscard]] std::size_t block_bytes() const noexcept;

    // A free block, or nothing when the pool is full.
    [[nodiscard]] std::optional<std::uint32_t> allocate();
    void release(std::uint32_t block);

    // Writes one token's keys or values (kv_heads * head_dim floats) into slot `slot` of a block.
    void write(std::uint32_t block, std::size_t layer, std::size_t slot, const float* keys,
               const float* values);

    // The first key or value of `slot` in a block for one KV head. Positions in a block are
    // `row_stride()` elements apart.
    template <typename T>
    [[nodiscard]] const T* keys(std::uint32_t block, std::size_t layer, std::size_t kv_head) const {
        return storage<T>() + offset(block, layer, 0, kv_head);
    }
    template <typename T>
    [[nodiscard]] const T* values(std::uint32_t block, std::size_t layer, std::size_t kv_head) const {
        return storage<T>() + offset(block, layer, 1, kv_head);
    }
    [[nodiscard]] std::size_t row_stride() const noexcept { return shape_.kv_heads * shape_.head_dim; }

  private:
    template <typename T>
    [[nodiscard]] const T* storage() const {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, std::uint16_t>);
        if constexpr (std::is_same_v<T, float>) {
            return f32_.data();
        } else {
            return f16_.data();
        }
    }

    // Element offset of (block, layer, keys or values, slot 0, kv head).
    [[nodiscard]] std::size_t offset(std::uint32_t block, std::size_t layer, std::size_t kind,
                                     std::size_t kv_head) const noexcept;

    KvShape shape_;
    std::size_t blocks_;
    KvType type_;
    std::vector<float> f32_;
    std::vector<std::uint16_t> f16_;
    std::vector<std::uint32_t> free_;
};

// One sequence's place in the cache: its block table and how many positions it holds.
struct Sequence {
    std::vector<std::uint32_t> blocks;
    std::size_t length = 0;
};

// Gives a sequence's blocks back to the cache and empties it.
void release(KvCache& cache, Sequence& sequence);

}  // namespace tunvord::model
