#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>

// How many threads to run on by default: the physical cores this process may use, capped by a
// cgroup v2 CPU quota (cpu.max) when one is set. Hyperthreads share a core's arithmetic units, so
// counting them adds threads without adding speed. Under a quota, threads shouldn't spin while
// they wait, since spinning spends the quota.
namespace tunvord::runtime {

struct ThreadDefault {
    std::size_t threads = 1;
    std::string source;  // how the number was found, for the startup log
    bool quota = false;  // a CPU quota is set, so threads shouldn't spin
};

// From the CPUs in this process's affinity mask and the files under `root` (/ normally; tests
// pass a directory of fake /sys and /proc files).
[[nodiscard]] ThreadDefault default_threads(std::span<const int> cpus, const std::filesystem::path& root);
// The same for this process.
[[nodiscard]] ThreadDefault default_threads();

}  // namespace tunvord::runtime
