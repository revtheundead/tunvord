#pragma once

#include <string_view>

// The configurable decoder and its named hook sites.
// Scaffold only: the library exists so the build, the layering check and the tests are in
// place before any engine code arrives.
namespace tunvord::model {

// The library's name, used by the smoke test to prove it builds and links.
[[nodiscard]] std::string_view library_name() noexcept;

}  // namespace tunvord::model
