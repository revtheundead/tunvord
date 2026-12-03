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

// attention_dot and attention_add.
template <typename T>
using AttentionDot = float (*)(const float* q, const T* k, std::size_t n);
template <typename T>
using AttentionAdd = void (*)(float weight, const T* v, float* acc, std::size_t n);

struct Table {
    Isa isa = Isa::scalar;
    QuantRows q8_0_rows = nullptr;  // null: dot_row
    QuantRows q4_k_rows = nullptr;
    QuantRows q6_k_rows = nullptr;
    Bf16Rows bf16_rows = nullptr;
    AttentionDot<float> dot_f32 = attention_dot<float>;
    AttentionDot<std::uint16_t> dot_f16 = attention_dot<std::uint16_t>;
    AttentionAdd<float> add_f32 = attention_add<float>;
    AttentionAdd<std::uint16_t> add_f16 = attention_add<std::uint16_t>;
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
float dot_f32_avx2(const float* q, const float* k, std::size_t n);
float dot_f16_avx2(const float* q, const std::uint16_t* k, std::size_t n);
void add_f32_avx2(float weight, const float* v, float* acc, std::size_t n);
void add_f16_avx2(float weight, const std::uint16_t* v, float* acc, std::size_t n);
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
float dot_f32_neon(const float* q, const float* k, std::size_t n);
float dot_f16_neon(const float* q, const std::uint16_t* k, std::size_t n);
void add_f32_neon(float weight, const float* v, float* acc, std::size_t n);
void add_f16_neon(float weight, const std::uint16_t* v, float* acc, std::size_t n);
void q8_0_rows_neon_dot(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols,
                        float* y, std::size_t rows);
void q4_k_rows_neon_dot(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols,
                        float* y, std::size_t rows);
void q6_k_rows_neon_dot(const std::byte* w, std::size_t stride, const std::byte* xq, std::size_t cols,
                        float* y, std::size_t rows);
#endif

}  // namespace tunvord::kernels
