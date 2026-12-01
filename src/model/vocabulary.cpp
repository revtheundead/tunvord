#include "tunvord/model/vocabulary.hpp"

#include <string>

namespace tunvord::model {

std::expected<tokenizer::Vocabulary, Error> read_vocabulary(const gguf::File& file) {
    auto fail = [](std::string message) { return std::unexpected(Error{std::move(message)}); };
    auto model = file.get_string("tokenizer.ggml.model");
    if (!model) {
        return fail(model.error().message);
    }
    if (*model != "gpt2") {
        return fail("tokenizer model " + std::string(*model) + " is not supported (gpt2 byte-level BPE is)");
    }
    auto tokens = file.get_strings("tokenizer.ggml.tokens");
    auto types = file.get_ints("tokenizer.ggml.token_type");
    auto merges = file.get_strings("tokenizer.ggml.merges");
    auto pre = file.get_string("tokenizer.ggml.pre");
    if (!tokens || !types || !merges || !pre) {
        return fail(!tokens   ? tokens.error().message
                    : !types  ? types.error().message
                    : !merges ? merges.error().message
                              : pre.error().message);
    }
    tokenizer::Vocabulary v;
    v.tokens.assign(tokens->begin(), tokens->end());
    v.merges.assign(merges->begin(), merges->end());
    v.pre = *pre;
    for (std::int64_t t : *types) {
        if (t < 1 || t > 6) {
            return fail("token type " + std::to_string(t) + " is not one GGUF defines");
        }
        v.types.push_back(static_cast<tokenizer::TokenType>(t));
    }
    if (file.find("tokenizer.ggml.normalizer.nfc") != nullptr) {
        auto nfc = file.get_bool("tokenizer.ggml.normalizer.nfc");
        if (!nfc) {
            return fail(nfc.error().message);
        }
        v.nfc = *nfc;
    }
    return v;
}

}  // namespace tunvord::model
