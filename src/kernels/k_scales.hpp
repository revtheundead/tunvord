#pragma once

#include <array>
#include <cstdint>
#include <cstring>

// The eight 6-bit scales and mins of a Q4_K block, all at once: the same values as scale_min_k4,
// in value order, for the kernels that need them fast. Little-endian, as both architectures are.
namespace tunvord::kernels {

struct KScales {
    std::array<std::uint8_t, 8> scale;
    std::array<std::uint8_t, 8> min;
};

inline KScales k_scales(const std::uint8_t* packed) {
    std::array<std::uint32_t, 3> u{};
    std::memcpy(u.data(), packed, sizeof u);
    const std::array<std::uint32_t, 2> scale = {u[0] & 0x3F3F3F3FU,
                                                (u[2] & 0x0F0F0F0FU) | ((u[0] >> 2U) & 0x30303030U)};
    const std::array<std::uint32_t, 2> min = {u[1] & 0x3F3F3F3FU,
                                              ((u[2] >> 4U) & 0x0F0F0F0FU) | ((u[1] >> 2U) & 0x30303030U)};
    KScales out{};
    std::memcpy(out.scale.data(), scale.data(), sizeof scale);
    std::memcpy(out.min.data(), min.data(), sizeof min);
    return out;
}

}  // namespace tunvord::kernels
