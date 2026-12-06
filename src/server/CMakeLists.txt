find_package(Threads REQUIRED)

# Mbed TLS: static libraries only, no programs, tests or install rules.
set(ENABLE_PROGRAMS OFF CACHE BOOL "" FORCE)
set(ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(MBEDTLS_FATAL_WARNINGS OFF CACHE BOOL "" FORCE)
set(USE_STATIC_MBEDTLS_LIBRARY ON CACHE BOOL "" FORCE)
set(USE_SHARED_MBEDTLS_LIBRARY OFF CACHE BOOL "" FORCE)
set(DISABLE_PACKAGE_CONFIG_AND_INSTALL ON CACHE BOOL "" FORCE)
set(LINK_WITH_PTHREAD ON CACHE BOOL "" FORCE)
set(TF_PSA_CRYPTO_USER_CONFIG_FILE "${PROJECT_SOURCE_DIR}/cmake/mbedtls/crypto_user_config.h" CACHE FILEPATH "" FORCE)
FetchContent_MakeAvailable(mbedtls)

# cpp-httplib is one header. Its classes change shape with the TLS backend, so the backend is
# set here, once, for every file that includes it: the server, `tunvord pull` and the tests.
FetchContent_MakeAvailable(httplib)
add_library(tunvord_httplib INTERFACE)
target_include_directories(tunvord_httplib SYSTEM INTERFACE "${httplib_SOURCE_DIR}")
target_compile_definitions(tunvord_httplib INTERFACE CPPHTTPLIB_MBEDTLS_SUPPORT)
target_link_libraries(tunvord_httplib INTERFACE mbedtls mbedx509 tfpsacrypto Threads::Threads)

tunvord_add_library(server DEPENDS runtime)
target_link_libraries(tunvord_server PRIVATE tunvord_httplib)

# Nayuki's QR Code generator, built as its own library without the project's warnings.
FetchContent_MakeAvailable(qrcodegen)
add_library(tunvord_qrcodegen STATIC "${qrcodegen_SOURCE_DIR}/cpp/qrcodegen.cpp")
target_include_directories(tunvord_qrcodegen SYSTEM PUBLIC "${qrcodegen_SOURCE_DIR}/cpp")
target_compile_features(tunvord_qrcodegen PUBLIC cxx_std_23)
target_link_libraries(tunvord_server PRIVATE tunvord_qrcodegen)

# The viewer's built files, embedded in the binary. CI and releases build them with the pinned
# Node; without them the listener serves a page saying how to build them.
set(TUNVORD_VIEWER_DIST "${PROJECT_SOURCE_DIR}/viewer/dist" CACHE PATH "the viewer's built files (viewer/dist)")
# CI's engine builds, and later the release lane, set TUNVORD_REQUIRE_VIEWER=ON in the
# environment, so a build that would embed the stub page fails instead.
option(TUNVORD_REQUIRE_VIEWER "fail if the viewer's built files are missing" "$ENV{TUNVORD_REQUIRE_VIEWER}")
if(TUNVORD_REQUIRE_VIEWER AND NOT EXISTS "${TUNVORD_VIEWER_DIST}/index.html")
  message(FATAL_ERROR "TUNVORD_REQUIRE_VIEWER is on, but ${TUNVORD_VIEWER_DIST}/index.html is missing: "
                      "build the viewer first (npm ci && npm run build in viewer/)")
endif()
file(GLOB_RECURSE viewer_files CONFIGURE_DEPENDS "${TUNVORD_VIEWER_DIST}/*")
set(viewer_cpp "${CMAKE_CURRENT_BINARY_DIR}/generated/viewer_assets.cpp")
add_custom_command(
  OUTPUT "${viewer_cpp}"
  COMMAND "${CMAKE_COMMAND}" "-DDIST=${TUNVORD_VIEWER_DIST}" "-DOUT=${viewer_cpp}"
          -P "${PROJECT_SOURCE_DIR}/cmake/embed_viewer.cmake"
  DEPENDS "${PROJECT_SOURCE_DIR}/cmake/embed_viewer.cmake" ${viewer_files}
  COMMENT "Embedding the viewer"
  VERBATIM)
target_sources(tunvord_server PRIVATE "${viewer_cpp}")
