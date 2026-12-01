#include "tunvord/runtime/memory.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <utility>

#include "tunvord/gguf/gguf.hpp"
#include "tunvord/model/kv_cache.hpp"
#include "tunvord/model/model.hpp"

namespace tunvord::runtime {

namespace {

std::optional<std::uint64_t> cgroup_max(const std::filesystem::path& root) {
    std::ifstream in(root / "proc/self/cgroup");
    std::string line;
    std::string group;
    while (std::getline(in, line)) {
        if (line.starts_with("0::")) {
            group = line.substr(3);
        }
    }
    if (group.empty()) {
        return std::nullopt;
    }
    std::ifstream max(root / "sys/fs/cgroup" / std::filesystem::path(group).relative_path() / "memory.max");
    std::string value;
    if (!(max >> value) || value == "max") {
        return std::nullopt;
    }
    try {
        return std::stoull(value);
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::optional<std::uint64_t> mem_available(const std::filesystem::path& root) {
    std::ifstream in(root / "proc/meminfo");
    std::string key;
    std::uint64_t kib = 0;
    std::string unit;
    while (in >> key >> kib) {
        std::getline(in, unit);
        if (key == "MemAvailable:") {
            return kib * 1024;
        }
    }
    return std::nullopt;
}

std::uint64_t round_up_positions(std::size_t positions) {
    return (positions + model::kBlockTokens - 1) / model::kBlockTokens * model::kBlockTokens;
}

}  // namespace

std::string format_bytes(std::uint64_t bytes) {
    std::array<char, 32> buf{};
    const double mib = static_cast<double>(bytes) / (1024.0 * 1024.0);
    if (mib >= 1024.0) {
        (void)std::snprintf(buf.data(), buf.size(), "%.1f GiB", mib / 1024.0);
    } else {
        (void)std::snprintf(buf.data(), buf.size(), "%.0f MiB", mib);
    }
    return buf.data();
}

std::optional<MemoryLimit> memory_limit(const std::filesystem::path& root) {
    const auto cgroup = cgroup_max(root);
    const auto available = mem_available(root);
    if (cgroup && (!available || *cgroup <= *available)) {
        return MemoryLimit{*cgroup, "the cgroup's memory.max"};
    }
    if (available) {
        return MemoryLimit{*available, "MemAvailable"};
    }
    return std::nullopt;
}

std::expected<MemoryNeeds, Error> model_needs(const std::string& path, std::size_t kv_bytes_per_value) {
    auto file = gguf::File::open(path);
    if (!file) {
        return std::unexpected(Error{file.error().message});
    }
    auto config = model::Config::read(*file);
    if (!config) {
        return std::unexpected(Error{config.error().message});
    }
    MemoryNeeds n;
    n.model_bytes = std::filesystem::file_size(path);
    n.kv_bytes_per_token = 2ULL * config->layers * config->kv_heads * config->head_dim * kv_bytes_per_value;
    n.per_stream_bytes = config->vocab * sizeof(float);
    n.model_context = config->context;
    return n;
}

std::expected<MemoryPlan, Error> plan_memory(const MemoryNeeds& needs, const MemoryAsk& ask,
                                             const std::optional<MemoryLimit>& limit) {
    auto fail = [](std::string m) { return std::unexpected(Error{std::move(m)}); };
    MemoryPlan p;
    std::size_t default_context = kDefaultContext;
    if (needs.model_context != 0) {
        default_context = std::min(default_context, needs.model_context);
    }
    p.context = ask.context.value_or(default_context);
    p.streams = ask.streams.value_or(kDefaultStreams);
    auto kv_tokens = [&] { return ask.kv_tokens.value_or(p.streams * p.context); };
    auto needed = [&] {
        return round_up_positions(kv_tokens()) * needs.kv_bytes_per_token +
               p.streams * needs.per_stream_bytes;
    };
    auto describe = [&] {
        return std::to_string(p.streams) + (p.streams == 1 ? " stream" : " streams") + " of " +
               std::to_string(p.context) + " positions (" + format_bytes(needed()) +
               " of KV cache and buffers)";
    };
    if (!limit) {
        p.kv_tokens = kv_tokens();
        p.kv_bytes = round_up_positions(p.kv_tokens) * needs.kv_bytes_per_token;
        p.reason = "no memory limit could be read, so " + describe() + " as configured";
        return p;
    }

    // Headroom: a twentieth of the limit, for everything this estimate doesn't see.
    const std::uint64_t reserved = needs.model_bytes + kFixedOverheadBytes + limit->bytes / 20;
    const std::string where = format_bytes(limit->bytes) + " (" + limit->source + ")";
    if (reserved >= limit->bytes) {
        return fail("the model (" + format_bytes(needs.model_bytes) +
                    ") and the engine's own memory don't fit in " + where +
                    "; use a smaller quantisation of the model or allow more memory");
    }
    p.budget_bytes = limit->bytes - reserved;
    const std::string wanted = describe();
    bool shrunk = false;
    while (needed() > p.budget_bytes) {
        if (!ask.streams && !ask.kv_tokens && p.streams > 1) {
            p.streams = std::max<std::size_t>(p.streams / 2, 1);
        } else if (!ask.context && p.context > kMinContext) {
            p.context = std::max(p.context / 2, kMinContext);
        } else {
            std::string given;
            for (const auto& [flag, set] : {std::pair{"--ctx-size", ask.context.has_value()},
                                            std::pair{"--max-streams", ask.streams.has_value()},
                                            std::pair{"--kv-tokens", ask.kv_tokens.has_value()}}) {
                if (set) {
                    given += given.empty() ? flag : std::string(", ") + flag;
                }
            }
            return fail(describe() + " needs more than the " + format_bytes(p.budget_bytes) + " left of " +
                        where + " after the model (" + format_bytes(needs.model_bytes) + ")" +
                        (given.empty() ? std::string("; this is the smallest configuration")
                                       : "; lower " + given + " or allow more memory"));
        }
        shrunk = true;
    }
    p.kv_tokens = kv_tokens();
    p.kv_bytes = round_up_positions(p.kv_tokens) * needs.kv_bytes_per_token;
    p.reason = shrunk ? wanted + " would not fit in the " + format_bytes(p.budget_bytes) + " left of " +
                            where + " after the model, so " + describe()
                      : describe() + ", within the " + format_bytes(p.budget_bytes) + " left of " + where +
                            " after the model";
    return p;
}

}  // namespace tunvord::runtime
