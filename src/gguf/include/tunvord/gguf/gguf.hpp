#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

// The GGUF reader: the header, the metadata and the tensor table of a GGUF file (versions 2
// and 3), with each tensor's data as a span into the file's bytes. Nothing is copied: strings
// and tensor data point into the mapped file, so a File must outlive everything read from it.
//
// GGUF files are untrusted input. Every count, length, shape and offset is checked against the
// bytes that are actually there before it is used, and a bad file returns an Error, never
// undefined behaviour. Only the tensor types tunvord has kernels for are accepted.
namespace tunvord::gguf {

// Tensor types, numbered as in GGML (stored as 32-bit ids in the file). Only the v1 types are listed.
enum class TensorType : std::uint8_t {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q8_0 = 8,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    bf16 = 30,
};

// How a type packs values: block_values values are stored in block_bytes bytes.
struct BlockLayout {
    std::uint32_t block_values;
    std::uint32_t block_bytes;
};

[[nodiscard]] BlockLayout block_layout(TensorType type) noexcept;
[[nodiscard]] std::string_view type_name(TensorType type) noexcept;

// Metadata value types, numbered as in the GGUF spec.
enum class ValueType : std::uint8_t {
    u8 = 0,
    i8 = 1,
    u16 = 2,
    i16 = 3,
    u32 = 4,
    i32 = 5,
    f32 = 6,
    boolean = 7,
    string = 8,
    array = 9,
    u64 = 10,
    i64 = 11,
    f64 = 12,
};

// One scalar: unsigned and signed integers are widened, floats become double.
using Scalar = std::variant<std::uint64_t, std::int64_t, double, bool, std::string_view>;

// A metadata value. A scalar has one item; an array has element_type and all its items.
// Arrays of arrays are rejected when reading: no model metadata tunvord reads uses them.
struct Value {
    ValueType type = ValueType::u8;
    ValueType element_type = ValueType::u8;
    std::vector<Scalar> items;
};

struct Tensor {
    std::string_view name;
    TensorType type = TensorType::f32;
    // Dimensions, innermost first, as GGUF stores them: shape[0] is the row length.
    std::vector<std::uint64_t> shape;
    std::span<const std::byte> data;

    [[nodiscard]] std::uint64_t row_length() const { return shape.at(0); }
    // Every dimension but the first, multiplied: the number of rows.
    [[nodiscard]] std::uint64_t rows() const;
    [[nodiscard]] std::uint64_t row_bytes() const;
};

struct Error {
    std::string message;
};

class MappedFile;

class File {
  public:
    // Maps the file read-only and reads it.
    [[nodiscard]] static std::expected<File, Error> open(const std::string& path);
    // Reads GGUF from bytes the caller keeps alive for as long as the File is used.
    [[nodiscard]] static std::expected<File, Error> parse(std::span<const std::byte> bytes);

    [[nodiscard]] std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] std::uint32_t alignment() const noexcept { return alignment_; }

    [[nodiscard]] const Value* find(std::string_view key) const;
    [[nodiscard]] const Tensor* tensor(std::string_view name) const;
    [[nodiscard]] const std::vector<Tensor>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] const std::vector<std::pair<std::string_view, Value>>& metadata() const noexcept {
        return metadata_;
    }

    // Typed reads of a scalar key. Integers are range-checked; a float key also accepts an
    // integer value. The error names the key and what was wrong.
    [[nodiscard]] std::expected<std::uint64_t, Error> get_uint(std::string_view key) const;
    [[nodiscard]] std::expected<double, Error> get_float(std::string_view key) const;
    [[nodiscard]] std::expected<bool, Error> get_bool(std::string_view key) const;
    [[nodiscard]] std::expected<std::string_view, Error> get_string(std::string_view key) const;
    [[nodiscard]] std::expected<std::vector<std::string_view>, Error> get_strings(std::string_view key) const;
    [[nodiscard]] std::expected<std::vector<std::int64_t>, Error> get_ints(std::string_view key) const;

  private:
    File() = default;

    std::shared_ptr<const MappedFile> mapping_;
    std::uint32_t version_ = 0;
    std::uint32_t alignment_ = 32;
    std::vector<std::pair<std::string_view, Value>> metadata_;
    std::unordered_map<std::string_view, std::size_t> metadata_index_;
    std::vector<Tensor> tensors_;
    std::unordered_map<std::string_view, std::size_t> tensor_index_;
};

// A read-only memory mapping of a whole file. Move-only; unmaps on destruction.
class MappedFile {
  public:
    [[nodiscard]] static std::expected<MappedFile, Error> open(const std::string& path);
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile();

    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return {data_, size_}; }

  private:
    MappedFile(const std::byte* data, std::size_t size) noexcept : data_(data), size_(size) {}
    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace tunvord::gguf
