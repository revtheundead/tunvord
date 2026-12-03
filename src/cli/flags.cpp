#include "flags.hpp"

#include <cstdio>
#include <exception>
#include <utility>

namespace tunvord::cli {

int usage_error(const std::string& message, std::string_view command) {
    (void)std::fprintf(stderr, "tunvord: %s\nRun `tunvord %.*s --help` for the options.\n", message.c_str(),
                       static_cast<int>(command.size()), command.data());
    return 2;
}

std::expected<Flags, std::string> parse_flags(std::span<const std::string_view> args,
                                              const std::vector<std::string>& switches,
                                              const std::vector<std::string>& valued) {
    Flags flags;
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string arg(args[i]);
        if (!arg.starts_with("--")) {
            flags.positional.push_back(arg);
            continue;
        }
        std::string value;
        bool inline_value = false;
        if (const auto eq = arg.find('='); eq != std::string::npos) {
            value = arg.substr(eq + 1);
            arg = arg.substr(0, eq);
            inline_value = true;
        }
        if (std::ranges::find(switches, arg) != switches.end() && !inline_value) {
            flags.switches.push_back(arg);
        } else if (std::ranges::find(valued, arg) != valued.end()) {
            if (!inline_value) {
                if (i + 1 >= args.size()) {
                    return std::unexpected(arg + " needs a value");
                }
                value = std::string(args[++i]);
            }
            flags.values.emplace(arg, value);
        } else {
            return std::unexpected("unknown option " + arg);
        }
    }
    return flags;
}

std::optional<std::size_t> to_size(const std::string& s) {
    std::size_t used = 0;
    try {
        const unsigned long long v = std::stoull(s, &used);
        if (used == s.size() && s.find('-') == std::string::npos) {
            return static_cast<std::size_t>(v);
        }
    } catch (const std::exception&) {
        return std::nullopt;
    }
    return std::nullopt;
}

}  // namespace tunvord::cli
