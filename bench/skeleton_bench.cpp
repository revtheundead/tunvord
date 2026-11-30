// Skeleton only: shows where kernel micro-benchmarks go and that Google Benchmark builds.
#include <benchmark/benchmark.h>

#include "tunvord/kernels/kernels.hpp"

static void BM_LibraryName(benchmark::State& state) {
    for (auto _ : state) {
        benchmark::DoNotOptimize(tunvord::kernels::library_name());
    }
}
BENCHMARK(BM_LibraryName);
