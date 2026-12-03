// Matrix-vector products and attention: the scalar reference against the best instruction set
// this CPU has. One thread. 16 rows of 1024 fit in cache; 3072 is a Qwen3-0.6B feed-forward
// matrix. Attention is one query head of Qwen3's 128 values over F16 keys and values.
#include <benchmark/benchmark.h>

#include <algorithm>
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

void run_attention(benchmark::State& state, k::Isa isa) {
    constexpr std::size_t kHead = 128;
    const auto positions = static_cast<std::size_t>(state.range(0));
    auto rng = generator();
    std::uniform_real_distribution<float> value(-1.0F, 1.0F);
    // Halves from 0.5 to 2.
    std::uniform_int_distribution<std::uint32_t> half(0x3800, 0x3FFF);
    std::vector<float> q(kHead);
    for (auto& v : q) {
        v = value(rng);
    }
    std::vector<std::uint16_t> kv(2 * positions * kHead);
    for (auto& v : kv) {
        v = static_cast<std::uint16_t>(half(rng));
    }
    std::vector<k::KvChunk<std::uint16_t>> chunks;
    for (std::size_t at = 0; at < positions; at += k::kAttentionChunk) {
        chunks.push_back({kv.data() + at * kHead, kv.data() + (positions + at) * kHead,
                          std::min(k::kAttentionChunk, positions - at)});
    }
    std::vector<float> out(kHead);
    const k::Isa before = k::active_isa();
    if (!k::set_isa(isa)) {
        state.SkipWithError("this CPU lacks the instruction set");
        return;
    }
    state.SetLabel(k::isa_name(isa));
    for (auto _ : state) {
        k::attention<std::uint16_t>(q, chunks, kHead, 0.0884F, out);
        benchmark::DoNotOptimize(out.data());
        benchmark::ClobberMemory();
    }
    (void)k::set_isa(before);
}

void BM_AttentionScalar(benchmark::State& state) { run_attention(state, k::Isa::scalar); }
void BM_AttentionBest(benchmark::State& state) { run_attention(state, k::best_isa()); }
BENCHMARK(BM_AttentionScalar)->Arg(256);
BENCHMARK(BM_AttentionBest)->Arg(256);
BENCHMARK(BM_Q8_0Scalar)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q8_0Best)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q4_KScalar)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q4_KBest)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q6_KScalar)->Arg(16)->Arg(3072);
BENCHMARK(BM_Q6_KBest)->Arg(16)->Arg(3072);
BENCHMARK(BM_Bf16Scalar)->Arg(16)->Arg(3072);
BENCHMARK(BM_Bf16Best)->Arg(16)->Arg(3072);

}  // namespace
