set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(benchmark)

add_executable(tunvord_bench skeleton_bench.cpp matvec_bench.cpp)
target_link_libraries(tunvord_bench PRIVATE tunvord::kernels benchmark::benchmark_main)
tunvord_apply_warnings(tunvord_bench)

# Whole-model decode speed on a real GGUF file, run by hand (the kernel-bench workflow).
add_executable(decode_bench decode_bench.cpp)
target_link_libraries(decode_bench PRIVATE tunvord::model)
tunvord_apply_warnings(decode_bench)

# Proves the harness builds and runs. Real kernel benchmarks arrive with the kernels, and CI
# compares their instruction counts, never shared-runner wall-clock time.
add_test(NAME Bench.Skeleton COMMAND tunvord_bench --benchmark_min_time=0.01s)
