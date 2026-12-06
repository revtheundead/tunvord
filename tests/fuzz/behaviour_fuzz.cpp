// Behaviour manifests arrive from anyone who can call the API or share a file: every text must
// load or be refused cleanly. A tensor named by reference resolves to a fixed one of the right size.
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "tunvord/intervene/intervene.hpp"
#include "use.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const auto manifest =
        nlohmann::json::parse(std::string_view(reinterpret_cast<const char*>(data), size), nullptr, false);
    if (manifest.is_discarded()) {
        return 0;
    }
    const tunvord::intervene::Target target{"Tiny-1", "sha", 4, 8, 16};
    const auto loaded = tunvord::intervene::from_manifest(
        manifest, target, [](std::string_view ref) -> std::optional<std::vector<float>> {
            if (ref == "sha256:direction") {
                return std::vector<float>(8, 0.5F);
            }
            if (ref == "sha256:rows") {
                return std::vector<float>(16, 0.25F);
            }
            return std::nullopt;
        });
    if (loaded) {
        tunvord::fuzz::use(loaded->behaviour.canonical());
    }
    tunvord::fuzz::use(loaded);
    return 0;
}
