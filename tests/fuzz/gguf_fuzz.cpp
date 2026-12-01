// GGUF files come from anywhere: every byte string must parse or fail cleanly, never crash.
#include <cstddef>
#include <cstdint>
#include <span>

#include "tunvord/gguf/gguf.hpp"
#include "use.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const std::span bytes(reinterpret_cast<const std::byte*>(data), size);
    auto file = tunvord::gguf::File::parse(bytes);
    if (file) {
        // Read every value through the typed getters, as the loader would.
        tunvord::fuzz::use(file->get_uint("general.alignment"));
        tunvord::fuzz::use(file->get_string("general.architecture"));
        tunvord::fuzz::use(file->get_strings("tokenizer.ggml.tokens"));
        tunvord::fuzz::use(file->tensor("token_embd.weight"));
    }
    return 0;
}
