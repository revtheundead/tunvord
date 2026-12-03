#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "tunvord/kernels/numerics.hpp"

// The scalar reference kernels. Every operation here is the definition of tunvord's numerics:
// a SIMD kernel added later must produce the same bits, and is tested for exactly that.
//
// Matrices are stored by rows, each row a whole number of blocks of its weight type, as GGUF
// stores them. A matrix-vector product never splits a row's sum: it is always one dot product
// in the fixed order of numerics.hpp, so results don't depend on batch size or thread count.
namespace tunvord::kernels {

enum class WeightType : std::uint8_t { f32, f16, bf16, q8_0, q4_0, q4_k, q5_k, q6_k };

// The form the activations take for a weight type's dot product: F32 for the float types,
// quantised to Q8_0 for Q8_0 and Q4_0, and to Q8_K for the K-quants.
enum class ActivationFormat : std::uint8_t { f32, q8_0, q8_k };

[[nodiscard]] ActivationFormat activation_format(WeightType type) noexcept;
[[nodiscard]] std::size_t block_values(WeightType type) noexcept;
[[nodiscard]] std::size_t block_bytes(WeightType type) noexcept;
// Bytes in one row of `cols` values; cols must be a whole number of blocks.
[[nodiscard]] std::size_t row_bytes(WeightType type, std::size_t cols) noexcept;

// Decodes one row of `out.size()` values to F32.
void dequantize_row(WeightType type, const std::byte* row, std::span<float> out);

// Bytes needed to hold one activation row of `cols` values in a format (0 for F32).
[[nodiscard]] std::size_t quantized_bytes(ActivationFormat format, std::size_t cols) noexcept;

// Quantises an activation row: per block, scale by the largest magnitude so it maps to 127, and
// round each value half to even. out must hold quantized_bytes(format, x.size()).
void quantize_activations(ActivationFormat format, std::span<const float> x, std::span<std::byte> out);

// One weight row times one activation row. `x` is the F32 row; `xq` the same row quantised to
// the weight type's activation format (unused, and may be null, for float weights).
[[nodiscard]] float dot_row(WeightType type, const std::byte* row, const float* x, const std::byte* xq,
                            std::size_t cols);

struct Matrix {
    WeightType type = WeightType::f32;
    const std::byte* data = nullptr;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// The instruction sets kernels are written for; neon_dot is NEON plus the dot-product instructions. A CPU
// that lacks one can't select it.
enum class Isa : std::uint8_t { scalar, avx2, neon, neon_dot };

[[nodiscard]] const char* isa_name(Isa isa) noexcept;
[[nodiscard]] std::optional<Isa> isa_from_name(std::string_view name) noexcept;
[[nodiscard]] Isa best_isa() noexcept;
// What matvec_rows uses now: best_isa() unless set_isa changed it.
[[nodiscard]] Isa active_isa() noexcept;
// Chooses the instruction set for the whole process, before any threads use the kernels. False,
// changing nothing, if this CPU lacks it. The results are the same bits whichever is chosen.
[[nodiscard]] bool set_isa(Isa isa) noexcept;

// y[r] = dot(row r, x) for r in [begin, end): the unit of work handed to each thread.
void matvec_rows(const Matrix& w, const float* x, const std::byte* xq, float* y, std::size_t begin,
                 std::size_t end);

// out = x / sqrt(mean(x^2) + eps) * weight. The sum of squares follows the partial-sum rule.
void rms_norm(std::span<const float> x, std::span<const float> weight, float eps, std::span<float> out);

// Cosines and sines for rotary position embeddings, computed once in double precision and
// rounded to float: entry [position * (head_dim / 2) + i] is for angle position * theta^(-2i / head_dim).
struct RopeTable {
    std::size_t head_dim = 0;
    std::size_t positions = 0;
    std::vector<float> cos;
    std::vector<float> sin;

    [[nodiscard]] static RopeTable make(std::size_t head_dim, std::size_t positions, double theta);
};

// Rotates one head in place, NEOX style (as Qwen uses): value i pairs with value i + head_dim / 2.
void rope_neox(std::span<float> head, const RopeTable& table, std::size_t position);

// Attention reads keys and values in chunks of kAttentionChunk positions, which is also the KV
// cache's block size, so a chunk is always one block.
inline constexpr std::size_t kAttentionChunk = 32;

// `count` consecutive positions' keys and values for one KV head, `stride` elements apart.
// T is float or std::uint16_t (IEEE half).
template <typename T>
struct KvChunk {
    const T* keys = nullptr;
    const T* values = nullptr;
    std::size_t count = 0;
};

// The scalar references of attention's two loops: q.k over n elements in the fixed partials, and
// acc[i] += weight * v[i] by FMA.
template <typename T>
[[nodiscard]] float attention_dot(const float* q, const T* k, std::size_t n);
template <typename T>
void attention_add(float weight, const T* v, float* acc, std::size_t n);

// The dot product of two vectors of one length, in the fixed partials: attention_dot<float> on the
// active instruction set. What probes score with.
[[nodiscard]] float dot(std::span<const float> a, std::span<const float> b);

// Attention for one query head, as an online softmax over the chunks in order: for each chunk,
// the scores q.k * scale, the running maximum and rescaling of the running sum and output, then
// each position's weight exp(score - max) added in position order. out = output / sum.
//
// The two loops inside it run on the active instruction set: the score's dot product (fixed
// partials) and adding weight * value. The softmax itself is scalar.
template <typename T>
void attention(std::span<const float> q, std::span<const KvChunk<T>> chunks, std::size_t stride, float scale,
               std::span<float> out);

}  // namespace tunvord::kernels
