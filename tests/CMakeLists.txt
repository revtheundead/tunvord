FetchContent_MakeAvailable(googletest)
include(GoogleTest)

# One test binary per area, from every *_test.cpp in tests/unit/<area>/. Tests read the
# committed fixtures (python -m tunvord.testdata) from TUNVORD_FIXTURES.
foreach(area kernels gguf tokenizer chat model observe intervene monitor runtime server cli)
  file(GLOB area_tests CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/unit/${area}/*_test.cpp")
  add_executable(${area}_tests ${area_tests})
  target_link_libraries(${area}_tests PRIVATE tunvord::${area} GTest::gtest_main)
  target_compile_definitions(${area}_tests PRIVATE TUNVORD_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
  tunvord_apply_warnings(${area}_tests)
  gtest_discover_tests(${area}_tests DISCOVERY_MODE PRE_TEST)
endforeach()
# The kernel tests read their fixture through the GGUF reader.
target_link_libraries(kernels_tests PRIVATE tunvord::gguf)
# The template tests read the transformers reference cases through the GGUF reader.
target_link_libraries(chat_tests PRIVATE tunvord::gguf)
# The tokenizer tests read vocabularies from GGUF files through the model library.
target_link_libraries(tokenizer_tests PRIVATE tunvord::model)
# The model tests read the tiny model and its reference through the GGUF reader.
target_link_libraries(model_tests PRIVATE tunvord::gguf)
# The server tests talk to a real listener through cpp-httplib's client.
target_link_libraries(server_tests PRIVATE tunvord_httplib)
# The pull tests run a local HTTP server standing in for Hugging Face.
target_link_libraries(cli_tests PRIVATE tunvord_httplib)

# The C++23 feature test is plain C++ with its own main, so the Alpine and zig lanes can
# compile it directly without CMake or GoogleTest.
add_executable(cxx23_features_test unit/cxx23/cxx23_features_test.cpp)
tunvord_apply_warnings(cxx23_features_test)
add_test(NAME Cxx23.Features COMMAND cxx23_features_test)

add_test(NAME Cli.Version COMMAND tunvord --version)
set_tests_properties(Cli.Version PROPERTIES PASS_REGULAR_EXPRESSION "^tunvord ${PROJECT_VERSION}\n$")

# The engine side of the correctness check against Hugging Face (python -m tunvord.correctness).
add_executable(teacher_forced tools/teacher_forced.cpp)
target_link_libraries(teacher_forced PRIVATE tunvord::model)
tunvord_apply_warnings(teacher_forced)

# The PR slice's checker (tunvord.reference.pr_slice writes its references). CI runs it on
# Qwen3-0.6B; here it runs on the tiny model, so every job tests the checker itself.
add_executable(pr_slice tools/pr_slice.cpp)
target_link_libraries(pr_slice PRIVATE tunvord::model)
tunvord_apply_warnings(pr_slice)
add_test(NAME PrSlice.TinyModelPassesItsSlice
         COMMAND pr_slice "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny-qwen3-bf16.gguf"
                 "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/pr-slice-tiny.gguf" 2)
set_tests_properties(PrSlice.TinyModelPassesItsSlice PROPERTIES PASS_REGULAR_EXPRESSION "\"passed\": true")
# And it must fail when the numbers are off: the Q8_0 file is up to about 0.5 away in the top 20.
add_test(NAME PrSlice.AQuantisedModelFailsTheBf16Slice
         COMMAND pr_slice "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny-qwen3-q8_0.gguf"
                 "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/pr-slice-tiny.gguf" 2)
set_tests_properties(PrSlice.AQuantisedModelFailsTheBf16Slice PROPERTIES PASS_REGULAR_EXPRESSION "\"passed\": false")
