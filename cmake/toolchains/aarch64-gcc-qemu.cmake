# The Cortex-A53 check: Ubuntu 24.04's aarch64 cross GCC 14, with every test run under QEMU
# user mode emulating a Cortex-A53 (Armv8.0-A, NEON without the dot-product, LSE or crypto
# extensions), the Raspberry Pi 3's core. An instruction the A53 lacks stops the test with
# SIGILL, so code meant for newer Arm cores can't slip into the generic build unnoticed.
#
#   apt-get install g++-14-aarch64-linux-gnu qemu-user
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc-14)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++-14)
# The baseline the Pi 3 runs, stated rather than left to the compiler's default.
set(CMAKE_C_FLAGS_INIT "-march=armv8-a")
set(CMAKE_CXX_FLAGS_INIT "-march=armv8-a")
set(CMAKE_FIND_ROOT_PATH /usr/aarch64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_CROSSCOMPILING_EMULATOR qemu-aarch64 -cpu cortex-a53 -L /usr/aarch64-linux-gnu)
