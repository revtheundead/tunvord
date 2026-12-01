#pragma once

#include <span>
#include <string_view>

// The command-line interface behind the tunvord executable.
//
//   tunvord --version
//   tunvord serve --model FILE.gguf [options]   (tunvord serve --help lists them)
namespace tunvord::cli {

// Runs the command in `args` (without the program name) and returns the exit code.
[[nodiscard]] int run(std::span<const std::string_view> args);

}  // namespace tunvord::cli
