# Every third-party library, pinned by URL and SHA-256. Downloads are cached inside the repo
# under .cache/ (FETCHCONTENT_BASE_DIR, set by the presets). Each pin needs a row in
# DEPENDENCIES.md, which scripts/check_licences.py checks.
include(FetchContent)
set(FETCHCONTENT_TRY_FIND_PACKAGE_MODE NEVER)

FetchContent_Declare(googletest
  URL https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz
  URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
  EXCLUDE_FROM_ALL SYSTEM)

FetchContent_Declare(benchmark
  URL https://github.com/google/benchmark/archive/refs/tags/v1.10.0.tar.gz
  URL_HASH SHA256=acc5c7c0fbed855c4aaa2d7c3c36fb82b0c15c28f4e151e3f679c2fc0aa404af
  EXCLUDE_FROM_ALL SYSTEM)

# Pinned now, made available with its first user (the request parser and manifests).
FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
  EXCLUDE_FROM_ALL SYSTEM)

# The tokenizer's pre-tokenizer regex (8-bit, Unicode, JIT off).
FetchContent_Declare(pcre2
  URL https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.49/pcre2-10.49.tar.gz
  URL_HASH SHA256=929f0b20e62879252a15886b06c89f1edef61a363cbd5826fb041080a5e557ae
  EXCLUDE_FROM_ALL SYSTEM)

# NFC normalisation before tokenizing.
FetchContent_Declare(utf8proc
  URL https://github.com/JuliaStrings/utf8proc/releases/download/v2.12.0/utf8proc-2.12.0.tar.gz
  URL_HASH SHA256=a393fbef160835fb315bc3e91ba8d86f7a73a7cec9e6198b6c60b848b498bfeb
  EXCLUDE_FROM_ALL SYSTEM)

# The HTTP server and client (header-only), for the OpenAI API and `tunvord pull`.
# Its own CMake project is skipped (SOURCE_SUBDIR has no CMakeLists.txt): it would link OpenSSL,
# zlib, Brotli or zstd whenever the build machine happens to have them.
FetchContent_Declare(httplib
  URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.69.0.tar.gz
  URL_HASH SHA256=b3c60c5bc4c86dfa5b84281229d31c5ac975bc1b99707104fa912f9982e342f1
  SOURCE_SUBDIR header-only
  EXCLUDE_FROM_ALL SYSTEM)

# TLS for `tunvord pull` (and later the server), through cpp-httplib's Mbed TLS backend; also the
# SHA-256 that checks model files. The 4.1 LTS line, supported to March 2029.
FetchContent_Declare(mbedtls
  URL https://github.com/Mbed-TLS/mbedtls/releases/download/mbedtls-4.1.2/mbedtls-4.1.2.tar.bz2
  URL_HASH SHA256=392215e5e4846df04e2f4c4516079303bd73edde837d8f3e68fb4d4d7ddf0126
  EXCLUDE_FROM_ALL SYSTEM)

# The monitor policy file, monitors.toml (header-only). Its own CMake project is skipped.
FetchContent_Declare(tomlplusplus
  URL https://github.com/marzer/tomlplusplus/archive/refs/tags/v3.5.1.tar.gz
  URL_HASH SHA256=4821c769370a6489b6a37814f16f3769eee0f2e733a5c129d5d99e2515a95c2b
  SOURCE_SUBDIR header-only
  EXCLUDE_FROM_ALL SYSTEM)

# QR codes for the observe listener's URL beyond localhost, shown in the terminal at startup.
# One C++ file; the archive's own build files are skipped.
FetchContent_Declare(qrcodegen
  URL https://github.com/nayuki/QR-Code-generator/archive/refs/tags/v1.8.0.tar.gz
  URL_HASH SHA256=2ec0a4d33d6f521c942eeaf473d42d5fe139abcfa57d2beffe10c5cf7d34ae60
  SOURCE_SUBDIR no-cmake-project
  EXCLUDE_FROM_ALL SYSTEM)
