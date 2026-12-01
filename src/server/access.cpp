#include "tunvord/server/access.hpp"

#include <arpa/inet.h>

#include <algorithm>
#include <array>
#include <cctype>

namespace tunvord::server {

namespace {

std::string lower(std::string_view s) {
    std::string out(s);
    std::ranges::transform(out, out.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

bool is_ipv4(const std::string& s) {
    std::array<unsigned char, 4> buf{};
    return inet_pton(AF_INET, s.c_str(), buf.data()) == 1;
}

bool is_ipv6(const std::string& s) {
    std::array<unsigned char, 16> buf{};
    return inet_pton(AF_INET6, s.c_str(), buf.data()) == 1;
}

}  // namespace

bool host_allowed(std::string_view host, const std::vector<std::string>& allowed) {
    std::string name;
    if (host.starts_with('[')) {
        // [v6] or [v6]:port
        const auto close = host.find(']');
        if (close == std::string_view::npos) {
            return false;
        }
        const auto rest = host.substr(close + 1);
        if (!rest.empty() && !rest.starts_with(':')) {
            return false;
        }
        return is_ipv6(std::string(host.substr(1, close - 1)));
    }
    const auto colon = host.find(':');
    name = lower(host.substr(0, colon));
    if (colon != std::string_view::npos && host.find(':', colon + 1) != std::string_view::npos) {
        return false;  // an unbracketed IPv6 literal isn't a valid Host
    }
    if (name.ends_with('.')) {
        name.pop_back();  // "localhost." is the same name
    }
    if (name.empty()) {
        return false;
    }
    if (name == "localhost" || name.ends_with(".localhost") || is_ipv4(name)) {
        return true;
    }
    return std::ranges::any_of(allowed, [&](const std::string& a) { return lower(a) == name; });
}

bool is_loopback(std::string_view listen_address) {
    const std::string a = lower(listen_address);
    if (a == "localhost" || a == "::1" || a == "[::1]") {
        return true;
    }
    std::array<unsigned char, 4> v4{};
    return inet_pton(AF_INET, a.c_str(), v4.data()) == 1 && v4[0] == 127;
}

bool constant_time_equal(std::string_view a, std::string_view b) noexcept {
    // Every byte of the longer string is visited whatever the contents.
    const std::size_t n = std::max(a.size(), b.size());
    unsigned diff = a.size() == b.size() ? 0U : 1U;
    for (std::size_t i = 0; i < n; ++i) {
        const auto x = i < a.size() ? static_cast<unsigned char>(a[i]) : 0U;
        const auto y = i < b.size() ? static_cast<unsigned char>(b[i]) : 0U;
        diff |= x ^ y;
    }
    return diff == 0;
}

bool bearer_matches(std::string_view authorization, std::string_view key) {
    constexpr std::string_view kScheme = "Bearer ";
    if (authorization.size() < kScheme.size()) {
        return false;
    }
    // The scheme name is case-insensitive (RFC 9110).
    for (std::size_t i = 0; i < kScheme.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(authorization[i])) !=
            std::tolower(static_cast<unsigned char>(kScheme[i]))) {
            return false;
        }
    }
    return constant_time_equal(authorization.substr(kScheme.size()), key);
}

}  // namespace tunvord::server
