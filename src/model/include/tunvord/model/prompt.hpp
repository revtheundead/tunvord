#pragma once

#include <cstdint>
#include <expected>
#include <vector>

#include "tunvord/chat/template.hpp"
#include "tunvord/model/model.hpp"
#include "tunvord/tokenizer/tokenizer.hpp"

namespace tunvord::model {

// The token ids of a rendered chat template. Control and other added tokens are recognised only
// where the template itself wrote every one of their bytes, so text from any message, tool call
// or tool result is always ordinary text, whatever it contains. Everything else is encoded in
// one pass, so for conversations whose inputs hold no added-token text the ids are exactly what
// Hugging Face gives for the rendered string.
[[nodiscard]] std::expected<std::vector<std::int32_t>, Error> encode_prompt(
    const tokenizer::Tokenizer& tokenizer, const chat::Rendered& rendered);

}  // namespace tunvord::model
