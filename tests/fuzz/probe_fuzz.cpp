// Probe files are shared between people: every byte string must parse or fail cleanly.
#include <cstddef>
#include <cstdint>
#include <span>

#include "tunvord/monitor/probe.hpp"
#include "use.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    tunvord::fuzz::use(
        tunvord::monitor::Probe::parse(std::span(reinterpret_cast<const std::byte*>(data), size)));
    return 0;
}
