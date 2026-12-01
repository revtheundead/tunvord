#include "tunvord/server/log.hpp"

#include <chrono>
#include <cstdio>
#include <format>

namespace tunvord::server {

std::string_view to_string(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::error:
            return "error";
        case LogLevel::warn:
            return "warn";
        case LogLevel::info:
            return "info";
        case LogLevel::debug:
            return "debug";
    }
    return "info";
}

Logger::Logger(LogLevel level, LogFormat format)
    : Logger(level, format, [](std::string_view line) {
          (void)std::fprintf(stderr, "%.*s\n", static_cast<int>(line.size()), line.data());
      }) {}

Logger::Logger(LogLevel level, LogFormat format, Sink sink)
    : level_(level), format_(format), sink_(std::move(sink)) {}

void Logger::log(LogLevel level, std::string_view event, const LogFields& fields) {
    if (!enabled(level)) {
        return;
    }
    const auto now = std::chrono::floor<std::chrono::milliseconds>(std::chrono::system_clock::now());
    const std::string time = std::format("{:%FT%TZ}", now);
    std::string line;
    if (format_ == LogFormat::json) {
        nlohmann::ordered_json j = {{"time", time}, {"level", to_string(level)}, {"event", event}};
        for (const auto& [key, value] : fields) {
            j[key] = value;
        }
        line = j.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
    } else {
        line = std::format("{} {:<5} {}", time, to_string(level), event);
        for (const auto& [key, value] : fields) {
            line += ' ';
            line += key;
            line += '=';
            line += value.is_string()
                        ? value.get<std::string>()
                        : value.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
        }
    }
    const std::scoped_lock lock(mutex_);
    sink_(line);
}

}  // namespace tunvord::server
