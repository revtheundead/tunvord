# PCRE2: the 8-bit library only, static, with Unicode properties and without JIT (smaller, and
# the same code path on every architecture).
set(PCRE2_BUILD_PCRE2_8 ON CACHE BOOL "" FORCE)
set(PCRE2_BUILD_PCRE2_16 OFF CACHE BOOL "" FORCE)
set(PCRE2_BUILD_PCRE2_32 OFF CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_JIT OFF CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_UNICODE ON CACHE BOOL "" FORCE)
set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_STATIC_LIBS ON CACHE BOOL "" FORCE)
set(UTF8PROC_INSTALL OFF CACHE BOOL "" FORCE)
set(UTF8PROC_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(pcre2 utf8proc)

tunvord_add_library(tokenizer)
target_link_libraries(tunvord_tokenizer PRIVATE pcre2-8-static utf8proc)
target_compile_definitions(tunvord_tokenizer PRIVATE PCRE2_CODE_UNIT_WIDTH=8 PCRE2_STATIC)
