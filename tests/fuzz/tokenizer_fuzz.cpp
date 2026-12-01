// Any text, valid UTF-8 or not, through the tiny model's tokenizer: encoding fails cleanly or
// gives ids that decode, and decoding then encoding again is stable.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

#include "tunvord/gguf/gguf.hpp"
#include "tunvord/model/vocabulary.hpp"
#include "tunvord/tokenizer/tokenizer.hpp"

namespace {

const tunvord::tokenizer::Tokenizer& tokenizer() {
    static const auto* t = [] {
        auto file = tunvord::gguf::File::open(std::string(TUNVORD_FIXTURES) + "/tiny-qwen3-bf16.gguf");
        auto vocabulary = tunvord::model::read_vocabulary(*file);
        return new tunvord::tokenizer::Tokenizer(
            std::move(*tunvord::tokenizer::Tokenizer::create(*vocabulary)));
    }();
    return *t;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const std::string_view text(reinterpret_cast<const char*>(data), size);
    for (auto specials : {tunvord::tokenizer::Specials::as_text, tunvord::tokenizer::Specials::parse}) {
        auto ids = tokenizer().encode(text, specials);
        if (!ids) {
            continue;  // invalid UTF-8
        }
        const std::string decoded = tokenizer().decode(*ids);
        // Encoding is NFC-normalising, so one more round trip changes nothing.
        auto again = tokenizer().encode(decoded, specials);
        if (!again || tokenizer().decode(*again) != decoded) {
            std::abort();
        }
    }
    return 0;
}
