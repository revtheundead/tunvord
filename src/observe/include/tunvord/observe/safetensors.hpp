#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// Reading and writing safetensors files: an 8-byte little-endian header length, a JSON header
// naming each tensor's type, shape and byte range, then the bytes. Captures and probe files use
// the format; model weights stay in GGUF.
//
// Files are untrusted input: every length, shape and range is checked against the bytes that are
// there, and a bad file is an Error.
namespace tunvord::observe {

struct Error {
    std::string message;
};

struct SafeTensor {
    std::string dtype;  // "F32", "I32", ...
    std::vector<std::size_t> shape;
    std::span<const std::byte> data;  // unaligned

    // The values of an F32 tensor, copied out; an error for any other type.
    [[nodiscard]] std::expected<std::vector<float>, Error> floats() const;
};

// A parsed file. Tensors point into the bytes given to parse().
struct SafeTensors {
    std::map<std::string, SafeTensor, std::less<>> tensors;
    std::map<std::string, std::string, std::less<>> metadata;

    [[nodiscard]] static std::expected<SafeTensors, Error> parse(std::span<const std::byte> bytes);
};

// Writes tensors to one file. The header can only be written once every tensor is known, so the
// bytes are kept until finish(); a capture starts a new file when this one is large enough.
class SafeTensorsWriter {
  public:
    void add(const std::string& name, std::span<const float> values, std::vector<std::size_t> shape);
    void add(const std::string& name, std::span<const std::int32_t> values, std::vector<std::size_t> shape);
    [[nodiscard]] std::size_t bytes() const noexcept { return data_.size(); }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    // The file's bytes, in memory; starts again empty.
    [[nodiscard]] std::vector<std::byte> take(const std::map<std::string, std::string>& metadata = {});
    // Writes the file, flushes it to disk and starts again empty.
    [[nodiscard]] std::expected<void, Error> finish(const std::filesystem::path& path,
                                                    const std::map<std::string, std::string>& metadata = {});

  private:
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<std::size_t> shape;
        std::size_t begin = 0;
        std::size_t end = 0;
    };
    void append(const std::string& name, std::string dtype, std::span<const std::byte> bytes,
                std::vector<std::size_t> shape);

    std::vector<Entry> entries_;
    std::vector<std::byte> data_;
};

}  // namespace tunvord::observe
