// Matrix-vector products: the scalar reference against matvec_rows on the best instruction set
// this CPU has. One thread. 16 rows of 1024 fit in cache; 3072 is a Qwen3-0.6B feed-forward matrix.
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

std::mt19937 generator() {
    // A fixed seed keeps runs comparable.
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc51-cpp)
    return std::mt19937(5);
}

std::vector<std::byte> q8_0_blocks(std::size_t count) {
    auto rng = generator();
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

std::vector<std::byte> bf16_values(std::size_t count) {
    auto rng = generator();
    std::uniform_real_distribution<float> value(-1.0F, 1.0F);
    std::vector<std::byte> out(count * 2);
    for (std::size_t i = 0; i < count; ++i) {
        const float f = value(rng);
        std::memcpy(out.data() + 2 * i, reinterpret_cast<const std::byte*>(&f) + 2, 2);  // the top half
    }
    return out;
}

void run(benchmark::State& state, k::WeightType type, k::Isa isa) {
    const auto rows = static_cast<std::size_t>(state.range(0));
    const bool q8 = type == k::WeightType::q8_0;
    const auto w = q8 ? q8_0_blocks(rows * kCols / k::kQK) : bf16_values(rows * kCols);
    const auto xq = q8_0_blocks(kCols / k::kQK);
    const std::vector<float> x(kCols, 0.75F);
    const k::Matrix m{type, w.data(), rows, kCols};
    std::vector<float> y(rows);
    const k::Isa before = k::active_isa();
    if (!k::set_isa(isa)) {
        state.SkipWithError("this CPU lacks the instruction set");
        return;
    }
    state.SetLabel(k::isa_name(isa));
    for (auto _ : state) {
        k::matvec_rows(m, x.data(), xq.data(), y.data(), 0, rows);
        benchmark::DoNotOptimize(y.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(rows * kCols));
    (void)k::set_isa(before);
}

void BM_Q8_0Scalar(benchmark::State& state) { run(state, k::WeightType::q8_0, k::Isa::scalar); }
void BM_Q8_0Best(benchmark::State& state) { run(state, k::WeightType::q8_0, k::best_isa()); }
void BM_Bf16Scalar(benchmark::State& state) { run(state, k::WeightType::bf16, k::Isa::scalar); }
void BM_Bf16Best(benchmark::State& state) { run(state, k::WeightType::bf16, k::best_isa()); }
BENCHMARK(BM_Q8_0Scalar)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q8_0Best)->Arg(16)->Arg(3072);
BENCHMARK(BM_Bf16Scalar)->Arg(16)->Arg(3072);
BENCHMARK(BM_Bf16Best)->Arg(16)->Arg(3072);

}  // namespace
