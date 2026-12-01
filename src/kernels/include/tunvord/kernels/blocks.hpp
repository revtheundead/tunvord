#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

// The byte layouts of the quantised block types, as GGML defines them (weights in GGUF files),
// plus Q8_K, the format activations are quantised to for the K-quant dot products. Kernels copy
// a block out of the file's bytes into these structs with memcpy, which is well defined for any
// alignment; the compiler turns it into plain loads.
namespace tunvord::kernels {

inline constexpr int kQK = 32;     // values in a Q4_0 or Q8_0 block
inline constexpr int kQK_K = 256;  // values in a K-quant superblock

// Q8_0: 32 int8 values and one half-precision scale. value = d * q.
struct BlockQ8_0 {
    std::uint16_t d;
    std::array<std::int8_t, kQK> qs;
};

// Q4_0: 32 four-bit values. Byte j holds value j in its low nibble and value j + 16 in its high
// nibble. value = d * (q - 8).
struct BlockQ4_0 {
    std::uint16_t d;
    std::array<std::uint8_t, kQK / 2> qs;
};

// Q4_K: 8 sub-blocks of 32 four-bit values, each with a 6-bit scale and 6-bit min packed into
// `scales` (see scale_min_k4). value = d * scale * q - dmin * min. In each 64-value chunk c,
// qs[32c + l] holds value 64c + l in its low nibble and value 64c + 32 + l in its high nibble.
struct BlockQ4_K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::array<std::uint8_t, 12> scales;
    std::array<std::uint8_t, kQK_K / 2> qs;
};

// Q5_K: Q4_K plus a fifth bit per value: bit s of qh[l] is the high bit of value 32s + l.
struct BlockQ5_K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::array<std::uint8_t, 12> scales;
    std::array<std::uint8_t, kQK_K / 8> qh;
    std::array<std::uint8_t, kQK_K / 2> qs;
};

// Q6_K: 16 sub-blocks of 16 six-bit values, each with an int8 scale. value = d * scale * (q - 32).
// Low four bits in ql, high two in qh; see decode_q6_k for the exact interleaving.
struct BlockQ6_K {
    std::array<std::uint8_t, kQK_K / 2> ql;
    std::array<std::uint8_t, kQK_K / 4> qh;
    std::array<std::int8_t, kQK_K / 16> scales;
    std::uint16_t d;
};

// Q8_K: an activation superblock. value = d * q, and bsums[g] is the sum of q over values
// 16g to 16g + 15, used to apply the K-quants' mins in integers.
struct BlockQ8_K {
    float d;
    std::array<std::int8_t, kQK_K> qs;
    std::array<std::int16_t, kQK_K / 16> bsums;
};

static_assert(sizeof(BlockQ8_0) == 34);
static_assert(sizeof(BlockQ4_0) == 18);
static_assert(sizeof(BlockQ4_K) == 144);
static_assert(sizeof(BlockQ5_K) == 176);
static_assert(sizeof(BlockQ6_K) == 210);

// The 6-bit scale and min of sub-block j (0 to 7) of a Q4_K or Q5_K block.
struct ScaleMin {
    std::uint8_t scale;
    std::uint8_t min;
};
[[nodiscard]] ScaleMin scale_min_k4(std::size_t j, const std::array<std::uint8_t, 12>& scales) noexcept;

}  // namespace tunvord::kernels
