// OpenAI request bodies from the network: any bytes must give a request or a 400, never a crash.
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "tunvord/server/api.hpp"
#include "use.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const std::string_view text(reinterpret_cast<const char*>(data), size);
    const auto body = tunvord::server::Json::parse(text, nullptr, false);
    if (body.is_discarded()) {
        return 0;
    }
    for (bool thinking : {false, true}) {
        if (auto chat = tunvord::server::parse_chat(body, thinking)) {
            tunvord::fuzz::use(tunvord::server::dump(chat->messages));
        } else {
            tunvord::fuzz::use(tunvord::server::dump(tunvord::server::to_json(chat.error())));
        }
    }
    tunvord::fuzz::use(tunvord::server::parse_completion(body));
    return 0;
}
