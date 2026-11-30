# Floating-point rules that keep SIMD kernels bit-identical to their scalar references:
# no compiler contraction into FMA anywhere (FMA only where written out), and no
# auto-vectorisation in reference code, which must sum in exactly the written order.
add_compile_options(-ffp-contract=off)

function(tunvord_reference_numerics target)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${target} PRIVATE -fno-tree-vectorize -fno-tree-slp-vectorize)
  else()
    target_compile_options(${target} PRIVATE -fno-vectorize -fno-slp-vectorize)
  endif()
endfunction()
