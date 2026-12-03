#pragma once

#include <algorithm>
#include <cstddef>
#include <expected>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// Command-line parsing shared by the commands.
namespace tunvord::cli {

// Prints the message and where to find the command's options; returns the exit code, 2.
int usage_error(const std::string& message, std::string_view command = "serve");

// Flags as --name value or --name=value; repeatable ones keep every value. Arguments that don't
// start with -- are positional.
struct Flags {
    std::multimap<std::string, std::string> values;
    std::vector<std::string> switches;
    std::vector<std::string> positional;

    [[nodiscard]] std::optional<std::string> get(const std::string& name) const {
        const auto [first, last] = values.equal_range(name);
        if (first == last) {
            return std::nullopt;
        }
        return std::prev(last)->second;  // the last one given wins
    }
    [[nodiscard]] bool has(const std::string& name) const {
        return std::ranges::find(switches, name) != switches.end();
    }
};

// Parses `args` against the allowed switches and valued flags, or says what is wrong.
[[nodiscard]] std::expected<Flags, std::string> parse_flags(std::span<const std::string_view> args,
                                                            const std::vector<std::string>& switches,
                                                            const std::vector<std::string>& valued);

// A whole number, or nothing.
[[nodiscard]] std::optional<std::size_t> to_size(const std::string& s);

}  // namespace tunvord::cli
