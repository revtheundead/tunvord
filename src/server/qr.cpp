#include "tunvord/server/qr.hpp"

#include <qrcodegen.hpp>

namespace tunvord::server {

std::string qr_terminal(std::string_view text) {
    const std::string copy(text);
    const auto qr = qrcodegen::QrCode::encodeText(copy.c_str(), qrcodegen::QrCode::Ecc::MEDIUM);
    constexpr int kQuiet = 4;
    const int size = qr.getSize();
    // Outside the symbol everything is light.
    auto light = [&](int x, int y) {
        return x < 0 || y < 0 || x >= size || y >= size || !qr.getModule(x, y);
    };
    std::string out;
    for (int y = -kQuiet; y < size + kQuiet; y += 2) {
        for (int x = -kQuiet; x < size + kQuiet; ++x) {
            const bool top = light(x, y);
            const bool bottom = light(x, y + 1);
            out += top && bottom ? "█" : top ? "▀" : bottom ? "▄" : " ";
        }
        out += '\n';
    }
    return out;
}

}  // namespace tunvord::server
