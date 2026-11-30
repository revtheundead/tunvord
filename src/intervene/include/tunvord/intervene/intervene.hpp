#pragma once

#include <string_view>

// The write path: the op pipeline, schedules and behaviour files.
// Scaffold only: the library exists so the build, the layering check and the tests are in
// place before any engine code arrives.
namespace tunvord::intervene {

// The library's name, used by the smoke test to prove it builds and links.
[[nodiscard]] std::string_view library_name() noexcept;

}  // namespace tunvord::intervene
