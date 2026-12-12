#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

// SHA-256 through Mbed TLS's PSA crypto API: no hashing code of our own.
namespace tunvord::server {

class Sha256 {
  public:
    Sha256();
    Sha256(const Sha256&) = delete;
    Sha256& operator=(const Sha256&) = delete;
    Sha256(Sha256&&) noexcept;
    Sha256& operator=(Sha256&&) noexcept;
    ~Sha256();

    void update(const void* data, std::size_t size);
    // The digest as 64 lowercase hex digits. The hasher can't be updated afterwards.
    [[nodiscard]] std::string hex();

  private:
    struct State;
    std::unique_ptr<State> state_;
};

// The SHA-256 of some bytes.
[[nodiscard]] std::string sha256_text(std::string_view bytes);

struct HashError {
    std::string message;
};

// The SHA-256 of a whole file, read in 4 MiB blocks; `progress` gets the bytes read so far.
[[nodiscard]] std::expected<std::string, HashError> sha256_file(
    const std::filesystem::path& path, const std::function<void(std::uint64_t)>& progress = {});

// The quick check of a large file against its pin: the SHA-256 of the file's size as 8
// little-endian bytes, then 64 chunks of 64 KiB at offsets spread evenly from the first byte to a
// last chunk that ends at the file's last byte. A file of at most 4 MiB is hashed whole after the
// size. It reads 4 MiB whatever the size, and finds a swapped, truncated or overwritten header or
// tail; damage between the chunks needs the full hash. scripts/scan_foreign_block.py computes the
// same digest.
inline constexpr std::size_t kSampleChunks = 64;
inline constexpr std::size_t kSampleChunk = std::size_t{64} << 10U;
[[nodiscard]] std::expected<std::string, HashError> sample_sha256_file(const std::filesystem::path& path);

}  // namespace tunvord::server
