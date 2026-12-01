find_package(Threads REQUIRED)

# cpp-httplib is one header; only server.cpp and the server tests include it.
FetchContent_MakeAvailable(httplib)
add_library(tunvord_httplib INTERFACE)
target_include_directories(tunvord_httplib SYSTEM INTERFACE "${httplib_SOURCE_DIR}")
target_link_libraries(tunvord_httplib INTERFACE Threads::Threads)

tunvord_add_library(server DEPENDS runtime)
target_link_libraries(tunvord_server PRIVATE tunvord_httplib)
