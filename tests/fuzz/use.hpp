#pragma once

// Fuzz targets call functions for what the sanitizers see while they run, not for their results;
// this marks a result as looked at, so nothing is discarded unread.
namespace tunvord::fuzz {

template <typename T>
void use(const T& result) {
    static thread_local unsigned long seen = 0;
    if constexpr (requires { result.empty(); }) {
        seen += result.empty() ? 0U : 1U;
    } else {
        seen += static_cast<bool>(result) ? 1U : 0U;
    }
}

}  // namespace tunvord::fuzz
