#include "tunvord/runtime/text_stream.hpp"

#include <algorithm>
#include <utility>

namespace tunvord::runtime {

std::size_t incomplete_utf8_tail(std::string_view text) noexcept {
    // Look back over at most three bytes for the lead byte of the last character.
    const std::size_t n = text.size();
    for (std::size_t back = 1; back <= std::min<std::size_t>(3, n); ++back) {
        const auto c = static_cast<unsigned char>(text[n - back]);
        if ((c & 0xC0U) == 0x80U) {
            continue;  // a continuation byte: keep looking for the lead
        }
        std::size_t length = 0;
        if ((c & 0xE0U) == 0xC0U) {
            length = 2;
        } else if ((c & 0xF0U) == 0xE0U) {
            length = 3;
        } else if ((c & 0xF8U) == 0xF0U) {
            length = 4;
        } else {
            return 0;  // ASCII or an invalid lead: nothing to wait for
        }
        return back < length ? back : 0;
    }
    return 0;
}

TextStream::TextStream(std::vector<std::string> stops) : stops_(std::move(stops)) {
    std::erase_if(stops_, [](const std::string& s) { return s.empty(); });
}

std::string TextStream::push(std::string_view bytes) {
    if (stopped_) {
        return {};
    }
    pending_.append(bytes);

    // A stop string can only start inside pending_: anything already sent could not have been
    // the start of one, or it would have been held back.
    std::size_t earliest = std::string::npos;
    for (const auto& stop : stops_) {
        earliest = std::min(earliest, pending_.find(stop));
    }
    if (earliest != std::string::npos) {
        stopped_ = true;
        std::string out = pending_.substr(0, earliest);
        pending_.clear();
        return out;
    }

    // Hold the longest end of pending_ that some stop string starts with.
    std::size_t hold = incomplete_utf8_tail(pending_);
    for (const auto& stop : stops_) {
        for (std::size_t k = std::min(stop.size() - 1, pending_.size()); k > hold; --k) {
            if (std::string_view(pending_).substr(pending_.size() - k) ==
                std::string_view(stop).substr(0, k)) {
                hold = k;
                break;
            }
        }
    }
    std::string out = pending_.substr(0, pending_.size() - hold);
    pending_.erase(0, pending_.size() - hold);
    return out;
}

std::string TextStream::finish() {
    if (stopped_) {
        return {};
    }
    return std::exchange(pending_, {});
}

}  // namespace tunvord::runtime
