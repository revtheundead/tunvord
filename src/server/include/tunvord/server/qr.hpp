#pragma once

#include <string>
#include <string_view>

// A QR code drawn in a terminal, two module rows per line with half blocks. Light modules are
// printed as blocks and dark ones as spaces, so it scans on a dark terminal, with a 4-module
// quiet zone. Error correction is level M.
namespace tunvord::server {

[[nodiscard]] std::string qr_terminal(std::string_view text);

}  // namespace tunvord::server
