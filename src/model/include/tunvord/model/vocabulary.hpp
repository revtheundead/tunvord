#pragma once

#include <expected>

#include "tunvord/gguf/gguf.hpp"
#include "tunvord/model/model.hpp"
#include "tunvord/tokenizer/tokenizer.hpp"

namespace tunvord::model {

// The tokenizer's vocabulary from a GGUF file's tokenizer.ggml.* keys. Only byte-level BPE
// ("gpt2") is supported. NFC follows tokenizer.ggml.normalizer.nfc when the file has it, and is
// on otherwise, since Qwen's tokenizers declare it.
[[nodiscard]] std::expected<tokenizer::Vocabulary, Error> read_vocabulary(const gguf::File& file);

}  // namespace tunvord::model
