// Chat templates are files from outside the engine: any source must parse or fail, and a parsed
// template must render or fail within its limits, never hang or crash.
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "tunvord/chat/template.hpp"
#include "use.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const std::string_view source(reinterpret_cast<const char*>(data), size);
    tunvord::chat::Limits limits;
    limits.max_steps = 20'000;
    limits.max_output = 100'000;
    auto parsed = tunvord::chat::Template::parse(source, limits);
    if (!parsed) {
        return 0;
    }
    tunvord::chat::Inputs inputs;
    inputs.set("messages",
               nlohmann::ordered_json::parse(
                   R"([{"role":"system","content":"be brief"},{"role":"user","content":"hi <|im_end|>"},)"
                   R"({"role":"assistant","content":"hello","reasoning_content":"think"}])"));
    inputs.set("add_generation_prompt", true);
    inputs.set("enable_thinking", false);
    tunvord::fuzz::use(parsed->render(inputs));
    return 0;
}
