// Q8_0 matrix-vector product: the scalar reference (dot_row) against matvec_rows, which uses the
// SIMD kernel where there is one. One thread. "small" fits in cache; "large" is a Qwen3-0.6B
// feed-forward matrix, 3.3 MB.
#include <benchmark/benchmark.h>

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "tunvord/kernels/blocks.hpp"
#include "tunvord/kernels/kernels.hpp"

namespace {

namespace k = tunvord::kernels;

constexpr std::size_t kCols = 1024;

std::vector<std::byte> random_blocks(std::size_t count) {
    // A fixed seed keeps runs comparable.
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc51-cpp)
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> value(-127, 127);
    std::vector<k::BlockQ8_0> blocks(count);
    for (auto& block : blocks) {
        block.d = 0x1C00;  // 2^-8
        for (auto& q : block.qs) {
            q = static_cast<std::int8_t>(value(rng));
        }
    }
    std::vector<std::byte> out(count * sizeof(k::BlockQ8_0));
    std::memcpy(out.data(), blocks.data(), out.size());
    return out;
}

void run(benchmark::State& state, bool scalar) {
    const auto rows = static_cast<std::size_t>(state.range(0));
    const std::size_t stride = k::row_bytes(k::WeightType::q8_0, kCols);
    const auto w = random_blocks(rows * kCols / k::kQK);
    const auto x = random_blocks(kCols / k::kQK);
    const k::Matrix m{k::WeightType::q8_0, w.data(), rows, kCols};
    std::vector<float> y(rows);
    for (auto _ : state) {
        if (scalar) {
            for (std::size_t r = 0; r < rows; ++r) {
                y[r] = k::dot_row(k::WeightType::q8_0, w.data() + r * stride, nullptr, x.data(), kCols);
            }
        } else {
            k::matvec_rows(m, nullptr, x.data(), y.data(), 0, rows);
        }
        benchmark::DoNotOptimize(y.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(rows * kCols));
}

void BM_Q8_0Scalar(benchmark::State& state) { run(state, true); }
void BM_Q8_0Matvec(benchmark::State& state) { run(state, false); }
BENCHMARK(BM_Q8_0Scalar)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q8_0Matvec)->Arg(16)->Arg(3072);

}  // namespace
