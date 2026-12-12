#include "tunvord/cli/catalog.hpp"

#include <algorithm>
#include <array>

namespace tunvord::cli {

namespace {

// Keep in step with [pull.*] in models.toml (python/tests/test_catalog.py checks it).
constexpr std::array kCatalog = {
    CatalogEntry{"qwen3-0_6b-q8_0", "Qwen/Qwen3-0.6B-GGUF", "23749fefcc72300e3a2ad315e1317431b06b590a",
                 "Qwen3-0.6B-Q8_0.gguf", 639446688,
                 "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031", "Apache-2.0",
                 "9f19dbc74d0cf6b0b7574c079c4bc771e3eb2776ea8ffcea38afb6004af90e3e"},
    CatalogEntry{"qwen3-1_7b-q8_0", "Qwen/Qwen3-1.7B-GGUF", "90862c4b9d2787eaed51d12237eafdfe7c5f6077",
                 "Qwen3-1.7B-Q8_0.gguf", 1834426016,
                 "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a", "Apache-2.0",
                 "74ad3553e8caf42842b23e8bf192e047293e82e810af5a310fedaaa0a26f79b0"},
    CatalogEntry{"qwen3-8b-q8_0", "Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974",
                 "Qwen3-8B-Q8_0.gguf", 8709518112,
                 "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6", "Apache-2.0"},
};

}  // namespace

std::span<const CatalogEntry> catalog() noexcept { return kCatalog; }

const CatalogEntry* find_model(std::string_view name) noexcept {
    const auto* it = std::ranges::find(kCatalog, name, &CatalogEntry::name);
    return it == kCatalog.end() ? nullptr : &*it;
}

}  // namespace tunvord::cli
