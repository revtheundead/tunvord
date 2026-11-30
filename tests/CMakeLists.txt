FetchContent_MakeAvailable(googletest)
include(GoogleTest)

# One smoke test per area: the library builds, links and sits at its level.
foreach(area kernels gguf tokenizer chat model observe intervene monitor runtime server cli)
  add_executable(${area}_smoke_test unit/${area}/${area}_smoke_test.cpp)
  target_link_libraries(${area}_smoke_test PRIVATE tunvord::${area} GTest::gtest_main)
  tunvord_apply_warnings(${area}_smoke_test)
  gtest_discover_tests(${area}_smoke_test DISCOVERY_MODE PRE_TEST)
endforeach()

# The C++23 feature test is plain C++ with its own main, so the Alpine and zig lanes can
# compile it directly without CMake or GoogleTest.
add_executable(cxx23_features_test unit/cxx23/cxx23_features_test.cpp)
tunvord_apply_warnings(cxx23_features_test)
add_test(NAME Cxx23.Features COMMAND cxx23_features_test)

add_test(NAME Cli.Version COMMAND tunvord --version)
set_tests_properties(Cli.Version PROPERTIES PASS_REGULAR_EXPRESSION "^tunvord ${PROJECT_VERSION}\n$")
