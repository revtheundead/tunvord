find_package(Threads REQUIRED)

tunvord_add_library(runtime DEPENDS model observe intervene monitor)
target_link_libraries(tunvord_runtime PUBLIC Threads::Threads)
