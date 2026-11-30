#pragma once

#include <string_view>

// The memory-mapped GGUF loader and per-tensor layout tags.
// Scaffold only: the library exists so the build, the layering check and the tests are in
// place before any engine code arrives.
namespace tunvord::gguf {

// The library's name, used by the smoke test to prove it builds and links.
[[nodiscard]] std::string_view library_name() noexcept;

}  // namespace tunvord::gguf
