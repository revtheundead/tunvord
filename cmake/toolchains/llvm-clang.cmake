# The glibc test lane: Clang from the pinned LLVM release tarball under .cache/toolchain/llvm
# (fetch it with scripts/toolchain.py), with its own libc++ and lld, so no distro compiler or
# C++ library is involved.
get_filename_component(_llvm "${CMAKE_CURRENT_LIST_DIR}/../../.cache/toolchain/llvm" ABSOLUTE)
if(NOT EXISTS "${_llvm}/bin/clang++")
  message(FATAL_ERROR "no pinned LLVM at ${_llvm}: run python3 scripts/toolchain.py fetch llvm")
endif()
set(CMAKE_C_COMPILER "${_llvm}/bin/clang")
set(CMAKE_CXX_COMPILER "${_llvm}/bin/clang++")
set(CMAKE_AR "${_llvm}/bin/llvm-ar")
set(CMAKE_RANLIB "${_llvm}/bin/llvm-ranlib")
set(CMAKE_CXX_FLAGS_INIT "-stdlib=libc++")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-fuse-ld=lld -stdlib=libc++ -Wl,-rpath,${_llvm}/lib/${CMAKE_HOST_SYSTEM_PROCESSOR}-unknown-linux-gnu")
