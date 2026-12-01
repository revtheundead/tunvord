#include "tunvord/runtime/cpu.hpp"

#include <sched.h>

#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

namespace tunvord::runtime {

namespace {

std::string read_line(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    return line;
}

// The cgroup v2 quota in whole CPUs (rounded down, at least 1), or 0 when there is none.
std::size_t quota_cpus(const std::filesystem::path& root, std::string& text) {
    // /proc/self/cgroup holds "0::/path" on a cgroup v2 host.
    std::ifstream in(root / "proc/self/cgroup");
    std::string line;
    std::string group;
    while (std::getline(in, line)) {
        if (line.starts_with("0::")) {
            group = line.substr(3);
        }
    }
    if (group.empty()) {
        return 0;
    }
    std::istringstream max(
        read_line(root / "sys/fs/cgroup" / std::filesystem::path(group).relative_path() / "cpu.max"));
    std::string quota;
    double period = 0;
    if (!(max >> quota >> period) || quota == "max" || period <= 0) {
        return 0;
    }
    double q = 0;
    try {
        q = std::stod(quota);
    } catch (const std::exception&) {
        return 0;
    }
    std::ostringstream s;
    s << q / period;
    text = s.str();
    return std::max<std::size_t>(static_cast<std::size_t>(q / period), 1);
}

}  // namespace

ThreadDefault default_threads(std::span<const int> cpus, const std::filesystem::path& root) {
    // Physical cores: distinct (package, core) pairs among the allowed CPUs.
    std::set<std::pair<std::string, std::string>> cores;
    bool topology = true;
    for (int cpu : cpus) {
        const auto dir = root / "sys/devices/system/cpu" / ("cpu" + std::to_string(cpu)) / "topology";
        const std::string package = read_line(dir / "physical_package_id");
        const std::string core = read_line(dir / "core_id");
        if (core.empty()) {
            topology = false;
            break;
        }
        cores.emplace(package, core);
    }
    ThreadDefault d;
    const std::size_t allowed = std::max<std::size_t>(cpus.size(), 1);
    if (topology && !cores.empty()) {
        d.threads = cores.size();
        d.source = std::to_string(cores.size()) + " physical cores among " + std::to_string(allowed) +
                   " allowed CPUs";
    } else {
        d.threads = allowed;
        d.source = std::to_string(allowed) + " allowed CPUs (no core topology to read)";
    }
    std::string quota_text;
    if (const std::size_t quota = quota_cpus(root, quota_text); quota != 0) {
        d.quota = true;
        if (quota < d.threads) {
            d.threads = quota;
            d.source = "the cgroup CPU quota of " + quota_text + " CPUs";
        } else {
            d.source += ", under a cgroup CPU quota of " + quota_text;
        }
    }
    return d;
}

ThreadDefault default_threads() {
    std::vector<int> cpus;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (std::size_t i = 0; i < CPU_SETSIZE; ++i) {
            if (CPU_ISSET(i, &set)) {
                cpus.push_back(static_cast<int>(i));
            }
        }
    }
    if (cpus.empty()) {
        for (unsigned i = 0; i < std::max(std::thread::hardware_concurrency(), 1U); ++i) {
            cpus.push_back(static_cast<int>(i));
        }
    }
    return default_threads(cpus, "/");
}

}  // namespace tunvord::runtime
