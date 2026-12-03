#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>

#include "tunvord/runtime/sampler.hpp"

// Fitting the server into the memory it has.
//
// The limit is the smaller of the cgroup v2 memory.max (a container's cap) and the memory the
// kernel reports as available (MemAvailable). The model file is mapped and every page of it is
// read on each token, so it must fit whole; what is left, less a fixed overhead and some
// headroom, is the KV cache's budget.
//
// Values given on the command line are kept as given. Those left to their defaults shrink to
// fit: first the number of streams (4, 2, 1), then the context (halving down to 512 positions).
// The server refuses to start only if even that doesn't fit, or if a given value doesn't, and
// says the numbers either way.
namespace tunvord::runtime {

struct MemoryLimit {
    std::uint64_t bytes = 0;
    std::string source;  // e.g. "cgroup memory.max" or "MemAvailable"
};

// The limit from the files under `root` (/ normally; tests pass fake /proc and /sys files), or
// nothing when neither can be read.
[[nodiscard]] std::optional<MemoryLimit> memory_limit(const std::filesystem::path& root = "/");

struct MemoryNeeds {
    std::uint64_t model_bytes = 0;         // the GGUF file, mapped whole
    std::uint64_t kv_bytes_per_token = 0;  // every layer's keys and values for one position
    std::uint64_t per_stream_bytes = 0;    // a running request's own buffers (its logits)
    std::size_t model_context = 0;         // the longest context the model supports (0: unknown)
};

// What the user asked for; unset values are the server's to choose.
struct MemoryAsk {
    std::optional<std::size_t> context = std::nullopt;
    std::optional<std::size_t> streams = std::nullopt;
    std::optional<std::size_t> kv_tokens = std::nullopt;
};

struct MemoryPlan {
    std::size_t context = 0;
    std::size_t streams = 0;
    std::size_t kv_tokens = 0;
    std::uint64_t kv_bytes = 0;
    std::uint64_t budget_bytes = 0;  // what the KV cache and streams could use
    std::string reason;              // for the startup log: what was chosen and why
};

inline constexpr std::size_t kDefaultContext = 4096;
inline constexpr std::size_t kDefaultStreams = 4;
inline constexpr std::size_t kMinContext = 512;
// Tokenizer tables, the chat template, scratch buffers and connection threads. Measured at 42 MiB
// beyond the KV plan on a Raspberry Pi 4 with Qwen3-0.6B, swapped pages included, and 44 to 45 MiB
// on x86-64; the rest is margin.
inline constexpr std::uint64_t kFixedOverheadBytes = std::uint64_t{64} << 20U;

// The plan for `limit`, or why nothing fits. Without a limit, the defaults (or the ask) as they are.
[[nodiscard]] std::expected<MemoryPlan, Error> plan_memory(const MemoryNeeds& needs, const MemoryAsk& ask,
                                                           const std::optional<MemoryLimit>& limit);

// The needs of a GGUF model file with a KV cache of `kv_bytes_per_value` (2 for F16, 4 for F32).
[[nodiscard]] std::expected<MemoryNeeds, Error> model_needs(const std::string& path,
                                                            std::size_t kv_bytes_per_value);

// Bytes as "1.4 GiB" or "450 MiB".
[[nodiscard]] std::string format_bytes(std::uint64_t bytes);

}  // namespace tunvord::runtime
