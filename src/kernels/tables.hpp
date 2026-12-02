#pragma once

#include <cstddef>

#include "tunvord/kernels/kernels.hpp"

// One table of kernels per instruction set. Every entry gives the same bits as dot_row, row by
// row, for every input whose values and scales are finite.
namespace tunvord::kernels {

// y[r] = dot(row r, x) for r in [0, rows), where row r starts at w + r * stride.
using QuantRows = void (*)(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols,
                           float* y, std::size_t rows);
using Bf16Rows = void (*)(const std::byte* w, std::size_t stride, const float* x, std::size_t cols, float* y,
                          std::size_t rows);

struct Table {
    Isa isa = Isa::scalar;
    QuantRows q8_0_rows = nullptr;  // null: dot_row
    QuantRows q4_k_rows = nullptr;
    QuantRows q6_k_rows = nullptr;
    Bf16Rows bf16_rows = nullptr;
};

[[nodiscard]] const Table& active_table() noexcept;

#if defined(__x86_64__)
void q8_0_rows_avx2(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols, float* y,
                    std::size_t rows);
void q4_k_rows_avx2(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols, float* y,
                    std::size_t rows);
void q6_k_rows_avx2(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols, float* y,
                    std::size_t rows);
void bf16_rows_avx2(const std::byte* w, std::size_t stride, const float* x, std::size_t cols, float* y,
                    std::size_t rows);
#endif
#if defined(__aarch64__)
void q8_0_rows_neon(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols, float* y,
                    std::size_t rows);
void q4_k_rows_neon(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols, float* y,
                    std::size_t rows);
void q6_k_rows_neon(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols, float* y,
                    std::size_t rows);
void bf16_rows_neon(const std::byte* w, std::size_t stride, const float* x, std::size_t cols, float* y,
                    std::size_t rows);
#endif

}  // namespace tunvord::kernels
