// Policy files are written by hand: every text must parse or fail cleanly.
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "tunvord/monitor/policy.hpp"
#include "use.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    tunvord::fuzz::use(
        tunvord::monitor::parse_policy(std::string_view(reinterpret_cast<const char*>(data), size), "/dir"));
    return 0;
}
