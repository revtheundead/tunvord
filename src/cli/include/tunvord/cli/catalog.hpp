#pragma once

#include <cstdint>
#include <span>
#include <string_view>

// The models `tunvord pull` can fetch, each pinned by repository, revision, file, size and
// SHA-256. The same entries are under [pull.*] in models.toml, and a test keeps the two equal.
namespace tunvord::cli {

struct CatalogEntry {
    std::string_view name;  // what `tunvord pull` and `serve --model` take
    std::string_view repo;  // on Hugging Face
    std::string_view revision;
    std::string_view file;
    std::uint64_t size = 0;
    std::string_view sha256;
    std::string_view licence;
};

[[nodiscard]] std::span<const CatalogEntry> catalog() noexcept;
// The entry with this name, or nullptr.
[[nodiscard]] const CatalogEntry* find_model(std::string_view name) noexcept;

}  // namespace tunvord::cli
