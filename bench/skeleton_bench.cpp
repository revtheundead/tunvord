// Kernel micro-benchmarks. CI compares their instruction counts, never shared-runner wall-clock time.
#include <benchmark/benchmark.h>

#include "tunvord/kernels/kernels.hpp"

static void BM_ExpF32(benchmark::State& state) {
    float x = -3.0F;
    for (auto _ : state) {
        benchmark::DoNotOptimize(tunvord::kernels::exp_f32(x));
        benchmark::ClobberMemory();
    }
}
BENCHMARK(BM_ExpF32);
