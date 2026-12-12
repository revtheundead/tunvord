#include "tunvord/server/system.hpp"

#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>

namespace tunvord::server {
namespace {

namespace fs = std::filesystem;

std::optional<std::string> slurp(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return std::nullopt;
    }
    std::ostringstream out;
    out << in.rdbuf();
    return std::move(out).str();
}

template <typename T>
std::optional<T> number(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
        text.remove_prefix(1);
    }
    T value{};
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end == text.data()) {
        return std::nullopt;
    }
    return value;
}

// "Name:   value kB" lines of /proc/self/status.
std::optional<std::uint64_t> status_field(std::string_view status, std::string_view name) {
    std::size_t at = 0;
    while (at < status.size()) {
        const std::size_t end = std::min(status.find('\n', at), status.size());
        const std::string_view line = status.substr(at, end - at);
        if (line.starts_with(name) && line.size() > name.size() && line[name.size()] == ':') {
            return number<std::uint64_t>(line.substr(name.size() + 1));
        }
        at = end + 1;
    }
    return std::nullopt;
}

bool cpu_zone(std::string_view type) {
    // x86 package sensors, Arm SoC and CPU zones; not batteries, Wi-Fi or ACPI fan zones.
    for (std::string_view k : {"x86_pkg_temp", "cpu", "CPU", "soc", "SOC", "k10temp", "coretemp"}) {
        if (type.find(k) != std::string_view::npos) {
            return true;
        }
    }
    return false;
}

}  // namespace

ProcessReading read_process(const SystemRoots& roots) {
    ProcessReading r;
    const fs::path self = roots.proc / "self";
    if (auto stat = slurp(self / "stat")) {
        // Fields after the command name, which is in parentheses and may contain spaces.
        const std::size_t close = stat->rfind(')');
        if (close != std::string::npos) {
            std::istringstream fields(stat->substr(close + 2));
            std::vector<std::string> f;
            for (std::string s; fields >> s;) {
                f.push_back(std::move(s));
            }
            // f[0] is field 3 (state): minflt is field 10, majflt 12, utime 14, stime 15,
            // num_threads 20, vsize 23.
            if (f.size() > 21) {
                const long ticks = sysconf(_SC_CLK_TCK);
                auto u = number<std::uint64_t>(f[11]);
                auto s = number<std::uint64_t>(f[12]);
                if (u && s && ticks > 0) {
                    r.cpu_seconds = static_cast<double>(*u + *s) / static_cast<double>(ticks);
                }
                r.minor_faults = number<std::uint64_t>(f[7]);
                r.major_faults = number<std::uint64_t>(f[9]);
                r.threads = number<std::uint64_t>(f[17]);
                r.vm_bytes = number<std::uint64_t>(f[20]);
            }
        }
    }
    if (auto status = slurp(self / "status")) {
        if (auto kb = status_field(*status, "VmRSS")) {
            r.rss_bytes = *kb * 1024;
        }
    }
    std::error_code ec;
    std::uint64_t fds = 0;
    for (fs::directory_iterator it(self / "fd", ec), end; !ec && it != end; it.increment(ec)) {
        ++fds;
    }
    if (!ec && fs::exists(self / "fd")) {
        r.open_fds = fds;
    }
    if (auto limits = slurp(self / "limits")) {
        const auto at = limits->find("Max open files");
        if (at != std::string::npos) {
            r.max_fds = number<std::uint64_t>(std::string_view(*limits).substr(at + 14));
        }
    }
    return r;
}

ThermalReading read_thermal(const SystemRoots& roots) {
    ThermalReading t;
    std::error_code ec;
    for (fs::directory_iterator it(roots.sys / "class/thermal", ec), end; !ec && it != end;
         it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (!name.starts_with("thermal_zone")) {
            continue;
        }
        auto type = slurp(it->path() / "type");
        auto temp = slurp(it->path() / "temp");
        if (!type || !temp || !cpu_zone(*type)) {
            continue;
        }
        if (auto milli = number<long>(*temp)) {
            const double c = static_cast<double>(*milli) / 1000.0;
            t.celsius = std::max(t.celsius.value_or(c), c);
        }
    }
    std::uint64_t total = 0;
    bool any = false;
    for (fs::directory_iterator it(roots.sys / "devices/system/cpu", ec), end; !ec && it != end;
         it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (!name.starts_with("cpu") || name.size() < 4 || name[3] < '0' || name[3] > '9') {
            continue;
        }
        if (auto count = slurp(it->path() / "thermal_throttle/package_throttle_count")) {
            if (auto n = number<std::uint64_t>(*count)) {
                total = std::max(total, *n);  // one package counter, repeated on each CPU
                any = true;
            }
        }
    }
    if (any) {
        t.throttle_events = total;
    }
    return t;
}

SystemSources find_sources(const SystemRoots& roots) {
    SystemSources s;
    s.process = read_process(roots).cpu_seconds.has_value();
    std::error_code ec;
    // The zone read_thermal reports: the hottest CPU zone, the lowest-named on a tie. Directory
    // order isn't fixed, so the first one found isn't a choice.
    std::optional<std::pair<long, std::string>> best;  // (millidegrees, zone directory name)
    for (fs::directory_iterator it(roots.sys / "class/thermal", ec), end; !ec && it != end;
         it.increment(ec)) {
        auto type = slurp(it->path() / "type");
        auto temp = slurp(it->path() / "temp");
        if (!type || !temp || !cpu_zone(*type)) {
            continue;
        }
        const long milli = number<long>(*temp).value_or(std::numeric_limits<long>::min());
        const auto dir = it->path().filename().string();
        if (!best || milli > best->first || (milli == best->first && dir < best->second)) {
            best = {milli, dir};
            s.thermal_zone = type->substr(0, type->find('\n'));
        }
    }
    s.throttle_count = read_thermal(roots).throttle_events.has_value();
    return s;
}

unsigned cpus_allowed(const SystemRoots& roots) {
    auto status = slurp(roots.proc / "self/status");
    if (!status) {
        return 0;
    }
    // "Cpus_allowed_list:  0-7,9"
    const auto at = status->find("Cpus_allowed_list:");
    if (at == std::string::npos) {
        return 0;
    }
    std::string_view list(*status);
    list = list.substr(at + 18);
    list = list.substr(0, list.find('\n'));
    unsigned count = 0;
    while (!list.empty()) {
        const std::size_t comma = std::min(list.find(','), list.size());
        std::string_view range = list.substr(0, comma);
        while (!range.empty() && (range.front() == ' ' || range.front() == '\t')) {
            range.remove_prefix(1);
        }
        const std::size_t dash = range.find('-');
        auto lo = number<unsigned>(range.substr(0, dash));
        auto hi = dash == std::string_view::npos ? lo : number<unsigned>(range.substr(dash + 1));
        if (!lo || !hi || *hi < *lo) {
            return 0;
        }
        count += *hi - *lo + 1;
        list.remove_prefix(std::min(comma + 1, list.size()));
    }
    return count;
}

Json make_sample(const SampleInput& in) {
    Json s = {{"t", in.unix_ms}, {"uptime_s", std::round(in.uptime_s)}};
    const auto& b = in.before;
    const auto& n = in.now;
    const double dt = in.interval_s > 0 ? in.interval_s : 1;
    if (n.cpu_seconds) {
        s["cpu_seconds_total"] = *n.cpu_seconds;
        if (b.cpu_seconds && in.cpus > 0) {
            // A share of the CPUs this process may use, 0 to 1.
            s["cpu_utilisation"] = std::clamp((*n.cpu_seconds - *b.cpu_seconds) / dt / in.cpus, 0.0, 1.0);
        }
    }
    auto put = [&](const char* key, const std::optional<std::uint64_t>& v) {
        if (v) {
            s[key] = *v;
        }
    };
    put("resident_memory_bytes", n.rss_bytes);
    put("virtual_memory_bytes", n.vm_bytes);
    put("open_fds", n.open_fds);
    put("max_fds", n.max_fds);
    put("threads", n.threads);
    put("page_faults_minor_total", n.minor_faults);
    put("page_faults_major_total", n.major_faults);
    if (in.thermal_now.celsius) {
        s["cpu_temperature_celsius"] = std::round(*in.thermal_now.celsius * 10) / 10;
    }
    if (in.thermal_now.throttle_events) {
        s["cpu_throttle_events_total"] = *in.thermal_now.throttle_events;
        if (in.thermal_before.throttle_events) {
            s["cpu_throttled"] = *in.thermal_now.throttle_events > *in.thermal_before.throttle_events;
        }
    }
    const auto& sb = in.stats_before;
    const auto& sn = in.stats_now;
    s["prefill_tokens_per_s"] = static_cast<double>(sn.prompt_tokens_total - sb.prompt_tokens_total) / dt;
    s["decode_tokens_per_s"] =
        static_cast<double>(sn.generated_tokens_total - sb.generated_tokens_total) / dt;
    s["prompt_tokens_total"] = sn.prompt_tokens_total;
    s["generated_tokens_total"] = sn.generated_tokens_total;
    s["streams_active"] = sn.active;
    s["streams_queued"] = sn.queued;
    s["kv_blocks_used"] = sn.kv_blocks_used;
    s["kv_blocks_total"] = sn.kv_blocks_total;
    s["kv_bytes_used"] = static_cast<std::uint64_t>(sn.kv_blocks_used) * in.kv_block_bytes;
    s["requests_per_minute"] = in.requests_last_minute;
    return s;
}

}  // namespace tunvord::server
