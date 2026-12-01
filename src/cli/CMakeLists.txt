tunvord_add_library(cli DEPENDS server runtime)
target_link_libraries(tunvord_cli PUBLIC tunvord_version)
# `tunvord pull` downloads over HTTPS and checks files with Mbed TLS's SHA-256.
target_link_libraries(tunvord_cli PRIVATE tunvord_httplib)

add_executable(tunvord main.cpp)
target_link_libraries(tunvord PRIVATE tunvord::cli)
tunvord_apply_warnings(tunvord)
