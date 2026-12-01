tunvord_add_library(kernels)
# Every kernel here is a scalar reference: no auto-vectorisation, so each sum runs in the
# written order (SIMD tables, when they arrive, live in their own files with their own flags).
tunvord_reference_numerics(tunvord_kernels)
