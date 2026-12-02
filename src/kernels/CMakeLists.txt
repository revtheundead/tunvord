find_package(Threads REQUIRED)

tunvord_add_library(kernels)
target_link_libraries(tunvord_kernels PUBLIC Threads::Threads)
# No auto-vectorisation, so each scalar reference sums in the written order. SIMD kernels are
# written out in their own files (avx2.cpp, neon.cpp), each empty on other architectures.
tunvord_reference_numerics(tunvord_kernels)
