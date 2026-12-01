#pragma once

#include <string>
#include <string_view>
#include <vector>

// Who may talk to the API.
//
// The Host check stops DNS rebinding: a web page on evil.example can point its own name at
// 127.0.0.1 and read a local API from the browser, but it can only do that through a DNS name it
// controls. So every request's Host must be a localhost name, an IP literal (v4, or v6 in
// brackets), or a name listed with --allowed-host. Anything else gets 421.
//
// Listening beyond localhost needs an API key (or an explicit --insecure-no-auth): a single bearer
// token, compared in constant time.
namespace tunvord::server {

// True if `host` (a Host header, with or without its port) may reach the server.
[[nodiscard]] bool host_allowed(std::string_view host, const std::vector<std::string>& allowed);

// True if the listen address only accepts connections from this machine.
[[nodiscard]] bool is_loopback(std::string_view listen_address);

// Compares two strings in time that depends only on their lengths, not on where they differ.
[[nodiscard]] bool constant_time_equal(std::string_view a, std::string_view b) noexcept;

// True if an Authorization header carries `Bearer <key>`.
[[nodiscard]] bool bearer_matches(std::string_view authorization, std::string_view key);

}  // namespace tunvord::server
