#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

#include "tunvord/cli/catalog.hpp"

// Downloading a catalog model over HTTPS, checked by size and SHA-256 before it is used.
//
// The file is written to <name>.gguf.part beside its final place and hashed as it arrives. An
// interrupted download resumes from the part file (whose bytes are hashed first). Only when the
// size and hash match the pin is it renamed to <name>.gguf, so a file under its final name has
// always been checked once.
namespace tunvord::cli {

struct PullError {
    std::string message;
};

// Where models live: $TUNVORD_MODELS, else $XDG_CACHE_HOME/tunvord/models, else
// ~/.cache/tunvord/models.
[[nodiscard]] std::filesystem::path models_dir();

// <dir>/<name>.gguf
[[nodiscard]] std::filesystem::path model_path(const std::filesystem::path& dir, const CatalogEntry& entry);

// The check every load runs on a pinned model: its size, then its sample digest when the pin has
// one (server::sample_sha256_file, 4 MiB read). Nothing if it passes, else what is wrong, worded
// for the user. The full hash is pull's, verify's and --verify's: about 10 s for the 1.7B file on
// a laptop without SHA instructions, longer on a Pi.
[[nodiscard]] std::optional<std::string> quick_check(const std::filesystem::path& file,
                                                     const CatalogEntry& entry);
// What a full hash that doesn't match the pin means, worded for the user.
[[nodiscard]] std::string damaged_message(const std::filesystem::path& file, const CatalogEntry& entry);

struct PullOptions {
    std::filesystem::path dir;
    std::string ca_file;  // a CA bundle to trust instead of the system's
    std::string base_url = "https://huggingface.co";
    // Bytes so far and in all, called as data arrives.
    std::function<void(std::uint64_t done, std::uint64_t total)> progress;
};

// Downloads the model unless a checked copy is already there; returns its path.
[[nodiscard]] std::expected<std::filesystem::path, PullError> pull(const CatalogEntry& entry,
                                                                   const PullOptions& options);

}  // namespace tunvord::cli
