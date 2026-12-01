#include "tunvord/model/prompt.hpp"

namespace tunvord::model {

std::expected<std::vector<std::int32_t>, Error> encode_prompt(const tokenizer::Tokenizer& tokenizer,
                                                              const chat::Rendered& rendered) {
    const chat::MarkedString& text = rendered.text;
    std::vector<std::uint8_t> from_template(text.text.size());
    for (std::size_t i = 0; i < from_template.size(); ++i) {
        from_template[i] = text.origin[i] == chat::kTemplate ? 1 : 0;
    }
    auto ids = tokenizer.encode(text.text, from_template);
    if (!ids) {
        return std::unexpected(Error{ids.error().message});
    }
    return std::move(*ids);
}

}  // namespace tunvord::model
