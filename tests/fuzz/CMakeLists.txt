# libFuzzer targets for the parsers that read input from outside (Clang only; the clang-fuzz
# preset). Each has a committed seed corpus in corpus/<target>/. The libraries are built with
# -fsanitize=fuzzer-no-link (cmake/sanitizers.cmake), so the fuzzer sees their coverage.
function(tunvord_fuzz_target name)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "LIBS")
  add_executable(${name}_fuzz ${name}_fuzz.cpp)
  target_link_libraries(${name}_fuzz PRIVATE ${ARG_LIBS})
  target_link_options(${name}_fuzz PRIVATE -fsanitize=fuzzer)
  target_compile_definitions(${name}_fuzz PRIVATE TUNVORD_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures")
  tunvord_apply_warnings(${name}_fuzz)
endfunction()

tunvord_fuzz_target(gguf LIBS tunvord::gguf)
tunvord_fuzz_target(tokenizer LIBS tunvord::model)
tunvord_fuzz_target(template LIBS tunvord::chat)
tunvord_fuzz_target(request LIBS tunvord::server)
tunvord_fuzz_target(probe LIBS tunvord::monitor)
tunvord_fuzz_target(policy LIBS tunvord::monitor)
tunvord_fuzz_target(behaviour LIBS tunvord::intervene)
tunvord_fuzz_target(control_vector LIBS tunvord::intervene)

# cpp-httplib's own fuzzers for the server, its header parser and its multipart parser, built
# from the pinned release as they come.
FetchContent_GetProperties(httplib SOURCE_DIR httplib_SOURCE_DIR)
foreach(name server header_parser multipart_parser)
  add_executable(httplib_${name}_fuzz "${httplib_SOURCE_DIR}/test/fuzzing/${name}_fuzzer.cc")
  target_link_libraries(httplib_${name}_fuzz PRIVATE tunvord_httplib)
  target_link_options(httplib_${name}_fuzz PRIVATE -fsanitize=fuzzer)
endforeach()
