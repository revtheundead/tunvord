#include "tunvord/gguf/gguf.hpp"

#include <bit>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

static_assert(std::endian::native == std::endian::little,
              "GGUF is read in place, which needs a little-endian host");

namespace tunvord::gguf {

namespace {

// The most dimensions a GGUF tensor may have, as in GGML.
constexpr std::uint32_t kMaxDims = 4;

std::unexpected<Error> fail(std::string message) { return std::unexpected(Error{std::move(message)}); }

// Reads little-endian values from the front of a byte span, checking every length first.
class Reader {
  public:
    explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}

    [[nodiscard]] std::size_t offset() const noexcept { return offset_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return bytes_.size() - offset_; }

    template <typename T>
    std::expected<T, Error> read() {
        static_assert(std::is_trivially_copyable_v<T>);
        if (remaining() < sizeof(T)) {
            return fail("file ends at byte " + std::to_string(offset_) + " inside a value");
        }
        T value;
        std::memcpy(&value, bytes_.data() + offset_, sizeof(T));
        offset_ += sizeof(T);
        return value;
    }

    std::expected<std::string_view, Error> read_string() {
        auto length = read<std::uint64_t>();
        if (!length) {
            return std::unexpected(length.error());
        }
        if (*length > remaining()) {
            return fail("string of " + std::to_string(*length) + " bytes at byte " + std::to_string(offset_) +
                        " runs past the end of the file");
        }
        const auto size = static_cast<std::size_t>(*length);
        std::string_view text(reinterpret_cast<const char*>(bytes_.data() + offset_), size);
        offset_ += size;
        return text;
    }

  private:
    std::span<const std::byte> bytes_;
    std::size_t offset_ = 0;
};

// The smallest number of bytes one element of a type takes, used to reject counts the file
// can't possibly hold before allocating anything for them.
std::size_t min_bytes(ValueType type) {
    switch (type) {
        case ValueType::u8:
        case ValueType::i8:
        case ValueType::boolean:
            return 1;
        case ValueType::u16:
        case ValueType::i16:
            return 2;
        case ValueType::u32:
        case ValueType::i32:
        case ValueType::f32:
            return 4;
        case ValueType::u64:
        case ValueType::i64:
        case ValueType::f64:
        case ValueType::string:  // the length prefix
        case ValueType::array:
            return 8;
    }
    return 1;
}

// Checked before casting: the enums have a one-byte base, so casting an unchecked 32-bit id
// would wrap (258 would become 2).
bool known_value_type(std::uint32_t raw) { return raw <= std::to_underlying(ValueType::f64); }

std::optional<TensorType> known_tensor_type(std::uint32_t raw) {
    for (auto type : {TensorType::f32, TensorType::f16, TensorType::q4_0, TensorType::q8_0, TensorType::q4_k,
                      TensorType::q5_k, TensorType::q6_k, TensorType::bf16}) {
        if (raw == std::to_underlying(type)) {
            return type;
        }
    }
    return std::nullopt;
}

std::expected<Scalar, Error> read_scalar(Reader& in, ValueType type) {
    auto widen = [](auto value) -> std::expected<Scalar, Error> {
        using T = decltype(value);
        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
            return Scalar{static_cast<double>(value)};
        } else if constexpr (std::is_signed_v<T>) {
            return Scalar{static_cast<std::int64_t>(value)};
        } else {
            return Scalar{static_cast<std::uint64_t>(value)};
        }
    };
    auto as = [&]<typename T>() -> std::expected<Scalar, Error> { return in.read<T>().and_then(widen); };
    switch (type) {
        case ValueType::u8:
            return as.template operator()<std::uint8_t>();
        case ValueType::i8:
            return as.template operator()<std::int8_t>();
        case ValueType::u16:
            return as.template operator()<std::uint16_t>();
        case ValueType::i16:
            return as.template operator()<std::int16_t>();
        case ValueType::u32:
            return as.template operator()<std::uint32_t>();
        case ValueType::i32:
            return as.template operator()<std::int32_t>();
        case ValueType::u64:
            return as.template operator()<std::uint64_t>();
        case ValueType::i64:
            return as.template operator()<std::int64_t>();
        case ValueType::f32:
            return as.template operator()<float>();
        case ValueType::f64:
            return as.template operator()<double>();
        case ValueType::boolean: {
            auto byte = in.read<std::uint8_t>();
            if (!byte) {
                return std::unexpected(byte.error());
            }
            if (*byte > 1) {
                return fail("boolean value " + std::to_string(*byte) + " is neither 0 nor 1");
            }
            return Scalar{*byte == 1};
        }
        case ValueType::string:
            return in.read_string().transform([](std::string_view s) { return Scalar{s}; });
        case ValueType::array:
            break;
    }
    return fail("value type " + std::to_string(std::to_underlying(type)) + " is not a scalar");
}

std::expected<Value, Error> read_value(Reader& in, std::uint32_t raw_type) {
    if (!known_value_type(raw_type)) {
        return fail("unknown value type " + std::to_string(raw_type));
    }
    const auto type = static_cast<ValueType>(raw_type);
    Value value{.type = type, .element_type = type, .items = {}};
    if (type != ValueType::array) {
        auto scalar = read_scalar(in, type);
        if (!scalar) {
            return std::unexpected(scalar.error());
        }
        value.items.push_back(*scalar);
        return value;
    }
    auto element = in.read<std::uint32_t>();
    auto count = element.and_then([&](std::uint32_t) { return in.read<std::uint64_t>(); });
    if (!count) {
        return std::unexpected(count.error());
    }
    if (!known_value_type(*element)) {
        return fail("array of unknown value type " + std::to_string(*element));
    }
    value.element_type = static_cast<ValueType>(*element);
    if (value.element_type == ValueType::array) {
        return fail("arrays of arrays are not supported");
    }
    if (*count > in.remaining() / min_bytes(value.element_type)) {
        return fail("array of " + std::to_string(*count) + " items runs past the end of the file");
    }
    value.items.reserve(static_cast<std::size_t>(*count));
    for (std::uint64_t i = 0; i < *count; ++i) {
        auto scalar = read_scalar(in, value.element_type);
        if (!scalar) {
            return std::unexpected(scalar.error());
        }
        value.items.push_back(*scalar);
    }
    return value;
}

std::expected<const Scalar*, Error> one_scalar(const File& file, std::string_view key) {
    const Value* value = file.find(key);
    if (value == nullptr) {
        return fail("missing key " + std::string(key));
    }
    if (value->type == ValueType::array) {
        return fail("key " + std::string(key) + " is an array, expected a single value");
    }
    return &value->items.front();
}

}  // namespace

BlockLayout block_layout(TensorType type) noexcept {
    switch (type) {
        case TensorType::f32:
            return {1, 4};
        case TensorType::f16:
        case TensorType::bf16:
            return {1, 2};
        case TensorType::q4_0:
            return {32, 18};
        case TensorType::q8_0:
            return {32, 34};
        case TensorType::q4_k:
            return {256, 144};
        case TensorType::q5_k:
            return {256, 176};
        case TensorType::q6_k:
            return {256, 210};
    }
    return {0, 0};
}

std::string_view type_name(TensorType type) noexcept {
    switch (type) {
        case TensorType::f32:
            return "F32";
        case TensorType::f16:
            return "F16";
        case TensorType::bf16:
            return "BF16";
        case TensorType::q4_0:
            return "Q4_0";
        case TensorType::q8_0:
            return "Q8_0";
        case TensorType::q4_k:
            return "Q4_K";
        case TensorType::q5_k:
            return "Q5_K";
        case TensorType::q6_k:
            return "Q6_K";
    }
    return "unknown";
}

std::uint64_t Tensor::rows() const {
    std::uint64_t n = 1;
    for (std::size_t i = 1; i < shape.size(); ++i) {
        n *= shape[i];
    }
    return n;
}

std::uint64_t Tensor::row_bytes() const {
    const BlockLayout layout = block_layout(type);
    return row_length() / layout.block_values * layout.block_bytes;
}

std::expected<File, Error> File::open(const std::string& path) {
    auto mapped = MappedFile::open(path);
    if (!mapped) {
        return std::unexpected(mapped.error());
    }
    auto mapping = std::make_shared<const MappedFile>(std::move(*mapped));
    auto file = parse(mapping->bytes());
    if (!file) {
        return std::unexpected(Error{path + ": " + file.error().message});
    }
    file->mapping_ = std::move(mapping);
    return file;
}

std::expected<File, Error> File::parse(std::span<const std::byte> bytes) {
    Reader in(bytes);
    File file;

    auto magic = in.read<std::uint32_t>();
    if (!magic || *magic != 0x46554747U) {  // "GGUF", little-endian
        return fail("not a GGUF file (bad magic)");
    }
    auto version = in.read<std::uint32_t>();
    if (!version) {
        return std::unexpected(version.error());
    }
    if (*version != 2 && *version != 3) {
        return fail("GGUF version " + std::to_string(*version) + " is not supported (2 and 3 are)");
    }
    file.version_ = *version;
    auto n_tensors = in.read<std::uint64_t>();
    auto n_metadata = n_tensors.and_then([&](std::uint64_t) { return in.read<std::uint64_t>(); });
    if (!n_metadata) {
        return std::unexpected(n_metadata.error());
    }

    // A metadata entry takes at least a key length, a type and one byte; a tensor entry at least
    // a name length, a dimension count, one dimension, a type and an offset.
    if (*n_metadata > in.remaining() / 13 || *n_tensors > in.remaining() / 32) {
        return fail("header counts more entries than the file can hold");
    }

    file.metadata_.reserve(static_cast<std::size_t>(*n_metadata));
    for (std::uint64_t i = 0; i < *n_metadata; ++i) {
        auto key = in.read_string();
        auto type = key.and_then([&](std::string_view) { return in.read<std::uint32_t>(); });
        if (!type) {
            return std::unexpected(type.error());
        }
        auto value = read_value(in, *type);
        if (!value) {
            return fail("key " + std::string(*key) + ": " + value.error().message);
        }
        if (!file.metadata_index_.emplace(*key, file.metadata_.size()).second) {
            return fail("duplicate key " + std::string(*key));
        }
        file.metadata_.emplace_back(*key, std::move(*value));
    }

    if (file.find("general.alignment") != nullptr) {
        auto alignment = file.get_uint("general.alignment");
        if (!alignment) {
            return std::unexpected(alignment.error());
        }
        if (*alignment == 0 || *alignment > (1U << 16) || !std::has_single_bit(*alignment)) {
            return fail("general.alignment " + std::to_string(*alignment) +
                        " is not a power of two up to 65536");
        }
        file.alignment_ = static_cast<std::uint32_t>(*alignment);
    }

    // Tensor offsets are relative to the data section, which starts at the next aligned byte
    // after the tensor table. Shapes and offsets are checked once its start is known.
    std::vector<std::uint64_t> offsets;
    file.tensors_.reserve(static_cast<std::size_t>(*n_tensors));
    offsets.reserve(static_cast<std::size_t>(*n_tensors));
    for (std::uint64_t i = 0; i < *n_tensors; ++i) {
        Tensor t;
        auto name = in.read_string();
        auto n_dims = name.and_then([&](std::string_view) { return in.read<std::uint32_t>(); });
        if (!n_dims) {
            return std::unexpected(n_dims.error());
        }
        t.name = *name;
        if (*n_dims == 0 || *n_dims > kMaxDims) {
            return fail("tensor " + std::string(t.name) + " has " + std::to_string(*n_dims) + " dimensions");
        }
        for (std::uint32_t d = 0; d < *n_dims; ++d) {
            auto dim = in.read<std::uint64_t>();
            if (!dim) {
                return std::unexpected(dim.error());
            }
            t.shape.push_back(*dim);
        }
        auto type = in.read<std::uint32_t>();
        auto offset = type.and_then([&](std::uint32_t) { return in.read<std::uint64_t>(); });
        if (!offset) {
            return std::unexpected(offset.error());
        }
        const auto tensor_type = known_tensor_type(*type);
        if (!tensor_type) {
            return fail("tensor " + std::string(t.name) + " has type " + std::to_string(*type) +
                        ", which tunvord has no kernels for");
        }
        t.type = *tensor_type;
        if (!file.tensor_index_.emplace(t.name, file.tensors_.size()).second) {
            return fail("duplicate tensor " + std::string(t.name));
        }
        file.tensors_.push_back(std::move(t));
        offsets.push_back(*offset);
    }

    const std::uint64_t align = file.alignment_;
    const std::uint64_t data_start = (in.offset() + align - 1) / align * align;
    if (data_start > bytes.size() && !file.tensors_.empty()) {
        return fail("file ends before its data section");
    }
    const std::uint64_t data_size = data_start < bytes.size() ? bytes.size() - data_start : 0;

    for (std::size_t i = 0; i < file.tensors_.size(); ++i) {
        Tensor& t = file.tensors_[i];
        const BlockLayout layout = block_layout(t.type);
        // The element count, refusing any shape whose size overflows 64 bits or exceeds the file.
        std::uint64_t elements = 1;
        for (std::uint64_t dim : t.shape) {
            if (dim == 0 || elements > data_size / dim) {
                return fail("tensor " + std::string(t.name) + " has a shape larger than the file");
            }
            elements *= dim;
        }
        if (t.shape[0] % layout.block_values != 0) {
            return fail("tensor " + std::string(t.name) + " has rows of " + std::to_string(t.shape[0]) +
                        " values, not a whole number of " + std::string(type_name(t.type)) + " blocks");
        }
        const std::uint64_t size = elements / layout.block_values * layout.block_bytes;
        if (offsets[i] % align != 0) {
            return fail("tensor " + std::string(t.name) + " is not aligned to " + std::to_string(align) +
                        " bytes");
        }
        if (offsets[i] > data_size || size > data_size - offsets[i]) {
            return fail("tensor " + std::string(t.name) + " runs past the end of the file");
        }
        t.data =
            bytes.subspan(static_cast<std::size_t>(data_start + offsets[i]), static_cast<std::size_t>(size));
    }
    return file;
}

const Value* File::find(std::string_view key) const {
    auto it = metadata_index_.find(key);
    return it == metadata_index_.end() ? nullptr : &metadata_[it->second].second;
}

const Tensor* File::tensor(std::string_view name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

std::expected<std::uint64_t, Error> File::get_uint(std::string_view key) const {
    return one_scalar(*this, key).and_then([&](const Scalar* s) -> std::expected<std::uint64_t, Error> {
        if (const auto* u = std::get_if<std::uint64_t>(s)) {
            return *u;
        }
        if (const auto* i = std::get_if<std::int64_t>(s); i != nullptr && *i >= 0) {
            return static_cast<std::uint64_t>(*i);
        }
        return fail("key " + std::string(key) + " is not a non-negative integer");
    });
}

std::expected<double, Error> File::get_float(std::string_view key) const {
    return one_scalar(*this, key).and_then([&](const Scalar* s) -> std::expected<double, Error> {
        if (const auto* d = std::get_if<double>(s)) {
            return *d;
        }
        if (const auto* u = std::get_if<std::uint64_t>(s)) {
            return static_cast<double>(*u);
        }
        if (const auto* i = std::get_if<std::int64_t>(s)) {
            return static_cast<double>(*i);
        }
        return fail("key " + std::string(key) + " is not a number");
    });
}

std::expected<bool, Error> File::get_bool(std::string_view key) const {
    return one_scalar(*this, key).and_then([&](const Scalar* s) -> std::expected<bool, Error> {
        if (const auto* b = std::get_if<bool>(s)) {
            return *b;
        }
        return fail("key " + std::string(key) + " is not a boolean");
    });
}

std::expected<std::string_view, Error> File::get_string(std::string_view key) const {
    return one_scalar(*this, key).and_then([&](const Scalar* s) -> std::expected<std::string_view, Error> {
        if (const auto* text = std::get_if<std::string_view>(s)) {
            return *text;
        }
        return fail("key " + std::string(key) + " is not a string");
    });
}

std::expected<std::vector<std::string_view>, Error> File::get_strings(std::string_view key) const {
    const Value* value = find(key);
    if (value == nullptr) {
        return fail("missing key " + std::string(key));
    }
    if (value->type != ValueType::array || value->element_type != ValueType::string) {
        return fail("key " + std::string(key) + " is not an array of strings");
    }
    std::vector<std::string_view> out;
    out.reserve(value->items.size());
    for (const Scalar& s : value->items) {
        out.push_back(std::get<std::string_view>(s));
    }
    return out;
}

std::expected<std::vector<std::int64_t>, Error> File::get_ints(std::string_view key) const {
    const Value* value = find(key);
    if (value == nullptr) {
        return fail("missing key " + std::string(key));
    }
    if (value->type != ValueType::array) {
        return fail("key " + std::string(key) + " is not an array");
    }
    std::vector<std::int64_t> out;
    out.reserve(value->items.size());
    for (const Scalar& s : value->items) {
        if (const auto* i = std::get_if<std::int64_t>(&s)) {
            out.push_back(*i);
        } else if (const auto* u = std::get_if<std::uint64_t>(&s);
                   u != nullptr &&
                   *u <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            out.push_back(static_cast<std::int64_t>(*u));
        } else {
            return fail("key " + std::string(key) + " is not an array of integers");
        }
    }
    return out;
}

}  // namespace tunvord::gguf
