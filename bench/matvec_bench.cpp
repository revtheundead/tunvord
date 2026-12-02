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

// Random bytes are valid blocks of any K-quant once the scales are finite halves.
template <typename Block>
std::vector<std::byte> k_blocks(std::size_t count) {
    auto rng = generator();
    std::uniform_int_distribution<int> value(0, 255);
    std::vector<std::byte> out(count * sizeof(Block));
    for (auto& b : out) {
        b = static_cast<std::byte>(value(rng));
    }
    const std::uint16_t d = 0x1C00;
    for (std::size_t i = 0; i < count; ++i) {
        std::memcpy(out.data() + i * sizeof(Block) + offsetof(Block, d), &d, sizeof d);
        if constexpr (requires { Block::dmin; }) {
            std::memcpy(out.data() + i * sizeof(Block) + offsetof(Block, dmin), &d, sizeof d);
        }
    }
    return out;
}

std::vector<std::byte> weights(k::WeightType type, std::size_t values) {
    switch (type) {
        case k::WeightType::q8_0:
            return q8_0_blocks(values / k::kQK);
        case k::WeightType::q4_k:
            return k_blocks<k::BlockQ4_K>(values / k::kQK_K);
        case k::WeightType::q6_k:
            return k_blocks<k::BlockQ6_K>(values / k::kQK_K);
        default:
            return bf16_values(values);
    }
}

void run(benchmark::State& state, k::WeightType type, k::Isa isa) {
    const auto rows = static_cast<std::size_t>(state.range(0));
    const auto w = weights(type, rows * kCols);
    std::vector<float> x(kCols);
    auto rng = generator();
    std::uniform_real_distribution<float> value(-1.0F, 1.0F);
    for (auto& v : x) {
        v = value(rng);
    }
    std::vector<std::byte> xq(k::quantized_bytes(k::activation_format(type), kCols));
    k::quantize_activations(k::activation_format(type), x, xq);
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
void BM_Q4_KScalar(benchmark::State& state) { run(state, k::WeightType::q4_k, k::Isa::scalar); }
void BM_Q4_KBest(benchmark::State& state) { run(state, k::WeightType::q4_k, k::best_isa()); }
void BM_Q6_KScalar(benchmark::State& state) { run(state, k::WeightType::q6_k, k::Isa::scalar); }
void BM_Q6_KBest(benchmark::State& state) { run(state, k::WeightType::q6_k, k::best_isa()); }
BENCHMARK(BM_Q8_0Scalar)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q8_0Best)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q4_KScalar)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q4_KBest)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q6_KScalar)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q6_KBest)->Arg(16)->Arg(3072);
BENCHMARK(BM_Bf16Scalar)->Arg(16)->Arg(3072);
BENCHMARK(BM_Bf16Best)->Arg(16)->Arg(3072);

}  // namespace
