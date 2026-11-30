tunvord_add_library(cli DEPENDS server runtime)
target_link_libraries(tunvord_cli PUBLIC tunvord_version)

add_executable(tunvord main.cpp)
target_link_libraries(tunvord PRIVATE tunvord::cli)
tunvord_apply_warnings(tunvord)
