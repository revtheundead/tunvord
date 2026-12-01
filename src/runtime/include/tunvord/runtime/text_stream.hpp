#pragma once

#include <string>
#include <string_view>
#include <vector>

// Turning generated token bytes into text that is safe to send while the reply is still being
// generated. Two things can't be sent yet:
//
//   - the end of a UTF-8 character split across tokens (a token can end mid-character);
//   - text that could be the start of a stop string, since the next token may complete it, and
//     a stop string itself is never sent.
//
// Everything before those is sent at once. When a stop string completes, the text before it is
// the last thing sent.
namespace tunvord::runtime {

class TextStream {
  public:
    explicit TextStream(std::vector<std::string> stops = {});

    // Adds one token's bytes and returns the text that can be sent now (possibly empty).
    [[nodiscard]] std::string push(std::string_view bytes);
    // The end of the reply: returns whatever was held back. A stop string never matched, so
    // held-back text is sent as it is; an unfinished character is sent as its raw bytes, which
    // JSON output replaces with U+FFFD.
    [[nodiscard]] std::string finish();

    [[nodiscard]] bool stopped() const noexcept { return stopped_; }

  private:
    std::vector<std::string> stops_;
    std::string pending_;  // bytes not sent yet
    bool stopped_ = false;
};

// The number of bytes at the end of `text` that begin a UTF-8 character but don't finish it
// (0 to 3). Invalid bytes are not held: they can never become valid.
[[nodiscard]] std::size_t incomplete_utf8_tail(std::string_view text) noexcept;

}  // namespace tunvord::runtime
