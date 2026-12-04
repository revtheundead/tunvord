FetchContent_MakeAvailable(tomlplusplus)

tunvord_add_library(monitor DEPENDS observe)
target_include_directories(tunvord_monitor SYSTEM PRIVATE "${tomlplusplus_SOURCE_DIR}/include")
