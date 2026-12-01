#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// Byte-level BPE, as Hugging Face `tokenizers` runs it for Qwen: added tokens are split out of
// the raw text first, each remaining stretch is NFC-normalised and split by the pre-tokenizer
// regex, and each piece's bytes are merged by rank. Token ids must equal Hugging Face's exactly.
//
// Whether added tokens are recognised in the text is chosen per call (Specials). The template
// interpreter uses this to keep control tokens out of anything a user wrote: text from a
// template literal is encoded with Specials::parse, and every input with Specials::as_text, so a
// user who types "<|im_start|>" gets the characters, never the control token.
namespace tunvord::tokenizer {

// Token types, numbered as in GGUF's tokenizer.ggml.token_type.
enum class TokenType : std::uint8_t {
    normal = 1,
    unknown = 2,
    control = 3,       // e.g. <|im_start|>
    user_defined = 4,  // added tokens that aren't control tokens, e.g. Qwen's <think>
    unused = 5,        // padding entries, never produced
    byte = 6,
};

// What a tokenizer is built from, as GGUF stores it.
struct Vocabulary {
    std::vector<std::string> tokens;  // byte-level text for normal tokens, raw text for added ones
    std::vector<TokenType> types;
    std::vector<std::string> merges;  // "left right", highest priority first
    std::string pre;                  // the pre-tokenizer's name, e.g. "qwen2"
    bool nfc = true;
};

struct Error {
    std::string message;
};

enum class Specials : std::uint8_t {
    parse,    // control and user-defined tokens written in the text become those tokens
    as_text,  // every byte is ordinary text
};

class Tokenizer {
  public:
    [[nodiscard]] static std::expected<Tokenizer, Error> create(const Vocabulary& vocabulary);

    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    ~Tokenizer();

    // Fails only on text that isn't valid UTF-8.
    [[nodiscard]] std::expected<std::vector<std::int32_t>, Error> encode(std::string_view text,
                                                                         Specials specials) const;
    // The same, with a byte mask choosing where added tokens may be recognised: one may match only
    // where every one of its bytes has a nonzero entry. The text is otherwise encoded in one pass,
    // so BPE pieces join across the mask's boundaries exactly as they would without it. A rendered
    // chat template uses this with nonzero entries for bytes written by the template itself.
    [[nodiscard]] std::expected<std::vector<std::int32_t>, Error> encode(
        std::string_view text, std::span<const std::uint8_t> special_allowed) const;
    // The bytes of the tokens, joined. A token can end inside a UTF-8 character, so the result
    // of decoding part of a sequence may not be valid UTF-8 on its own.
    [[nodiscard]] std::string decode(std::span<const std::int32_t> ids) const;

    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] TokenType type(std::int32_t id) const;
    // The id of a token by its exact text (byte-level for normal tokens), if there is one.
    [[nodiscard]] std::optional<std::int32_t> find(std::string_view token) const;

  private:
    struct Impl;
    explicit Tokenizer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace tunvord::tokenizer
