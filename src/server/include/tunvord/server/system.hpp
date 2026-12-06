#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "tunvord/runtime/engine.hpp"
#include "tunvord/server/api.hpp"

// What the engine's process and machine are doing, read once a second from /proc and /sys.
//
// A source that can't be read leaves its value absent, never zero: a laptop in a container may
// have no thermal zones, and "0 °C" would be a lie. The roots are parameters so tests can give a
// fake tree.
namespace tunvord::server {

struct SystemRoots {
    std::filesystem::path proc = "/proc";
    std::filesystem::path sys = "/sys";
};

// One reading of the counters; rates come from two of them.
struct ProcessReading {
    std::optional<double> cpu_seconds;  // user plus system time
    std::optional<std::uint64_t> rss_bytes;
    std::optional<std::uint64_t> vm_bytes;
    std::optional<std::uint64_t> minor_faults;
    std::optional<std::uint64_t> major_faults;
    std::optional<std::uint64_t> open_fds;
    std::optional<std::uint64_t> max_fds;
    std::optional<std::uint64_t> threads;
};

struct ThermalReading {
    std::optional<double> celsius;                 // the hottest CPU zone
    std::optional<std::uint64_t> throttle_events;  // summed over CPUs, since boot
};

// Which sources were found, for the startup log.
struct SystemSources {
    bool process = false;
    std::string thermal_zone;  // the zone's type, or empty
    bool throttle_count = false;
};

[[nodiscard]] ProcessReading read_process(const SystemRoots& roots);
[[nodiscard]] ThermalReading read_thermal(const SystemRoots& roots);
[[nodiscard]] SystemSources find_sources(const SystemRoots& roots);
// Logical CPUs this process may run on, from /proc/self/status; 0 if unknown.
[[nodiscard]] unsigned cpus_allowed(const SystemRoots& roots);

// Turns readings one interval apart into the `system` event's sample. Fields whose source is
// missing are left out. `finished` counts requests ended in the last minute.
struct SampleInput {
    std::int64_t unix_ms = 0;
    double interval_s = 1;
    double uptime_s = 0;
    unsigned cpus = 0;
    ProcessReading before, now;
    ThermalReading thermal_before, thermal_now;
    runtime::Stats stats_before, stats_now;
    std::size_t kv_block_bytes = 0;
    std::size_t requests_last_minute = 0;
};
[[nodiscard]] Json make_sample(const SampleInput& in);

}  // namespace tunvord::server
