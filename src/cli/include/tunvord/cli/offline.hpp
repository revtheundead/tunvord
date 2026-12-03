#pragma once

#include <span>
#include <string_view>

namespace tunvord::cli {

// `tunvord capture` and `tunvord score`: run prompts from a JSONL file through the engine without
// generating anything, and write their hidden states or their monitors' scores.
[[nodiscard]] int offline_command(std::string_view command, std::span<const std::string_view> args);

}  // namespace tunvord::cli
