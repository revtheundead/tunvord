#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The server's log: one line per event, as JSON or as readable text, to stderr by default.
//
// Lines carry ids, sizes, timings and outcomes, never prompt or reply text, at any level. The
// fields a caller can pass are typed so that a message's text can't slip in by accident: there is
// no field for free text other than the event name and error messages the server wrote itself.
namespace tunvord::server {

enum class LogLevel : std::uint8_t { error, warn, info, debug };
enum class LogFormat : std::uint8_t { json, text };

using LogFields = std::vector<std::pair<std::string, nlohmann::ordered_json>>;

class Logger {
  public:
    using Sink = std::function<void(std::string_view line)>;

    // Writes to stderr; `format` is usually text when stderr is a terminal, JSON otherwise.
    Logger(LogLevel level, LogFormat format);
    // Writes each line (without its newline) to `sink`, for tests.
    Logger(LogLevel level, LogFormat format, Sink sink);

    [[nodiscard]] bool enabled(LogLevel level) const noexcept { return level <= level_; }
    void log(LogLevel level, std::string_view event, const LogFields& fields = {});

  private:
    LogLevel level_;
    LogFormat format_;
    Sink sink_;
    std::mutex mutex_;
};

[[nodiscard]] std::string_view to_string(LogLevel level) noexcept;

}  // namespace tunvord::server
