#include "tunvord/observe/safetensors.hpp"

#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <utility>

namespace tunvord::observe {

namespace {

using Json = nlohmann::ordered_json;

constexpr std::size_t kMaxHeader = std::size_t{16} << 20U;

std::unexpected<Error> fail(std::string message) { return std::unexpected(Error{std::move(message)}); }

std::size_t dtype_bytes(std::string_view dtype) {
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") {
        return 8;
    }
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") {
        return 4;
    }
    if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") {
        return 2;
    }
    if (dtype == "I8" || dtype == "U8" || dtype == "BOOL") {
        return 1;
    }
    return 0;
}

std::expected<SafeTensor, Error> read_entry(const std::string& name, const Json& entry,
                                            std::span<const std::byte> data) {
    if (!entry.is_object()) {
        return fail("tensor " + name + " isn't an object");
    }
    const auto dtype = entry.find("dtype");
    const auto shape = entry.find("shape");
    const auto offsets = entry.find("data_offsets");
    if (dtype == entry.end() || !dtype->is_string() || shape == entry.end() || !shape->is_array() ||
        offsets == entry.end() || !offsets->is_array() || offsets->size() != 2 ||
        !(*offsets)[0].is_number_unsigned() || !(*offsets)[1].is_number_unsigned()) {
        return fail("tensor " + name + " needs a dtype, a shape and two data_offsets");
    }
    SafeTensor t;
    t.dtype = dtype->get<std::string>();
    std::size_t bytes = dtype_bytes(t.dtype);
    if (bytes == 0) {
        return fail("tensor " + name + " has an unknown type " + t.dtype);
    }
    for (const auto& d : *shape) {
        if (!d.is_number_unsigned()) {
            return fail("tensor " + name + " has a bad shape");
        }
        const auto n = d.get<std::uint64_t>();
        if (n != 0 && bytes > std::numeric_limits<std::size_t>::max() / n) {
            return fail("tensor " + name + " is too large");
        }
        bytes *= n;
        t.shape.push_back(n);
    }
    const auto begin = (*offsets)[0].get<std::uint64_t>();
    const auto end = (*offsets)[1].get<std::uint64_t>();
    if (begin > end || end > data.size() || end - begin != bytes) {
        return fail("tensor " + name + " has offsets that don't fit its shape or the file");
    }
    t.data = data.subspan(begin, end - begin);
    return t;
}

}  // namespace

std::expected<std::vector<float>, Error> SafeTensor::floats() const {
    if (dtype != "F32") {
        return fail("expected an F32 tensor, found " + dtype);
    }
    std::vector<float> out(data.size() / sizeof(float));
    if (!out.empty()) {
        std::memcpy(out.data(), data.data(), out.size() * sizeof(float));
    }
    return out;
}

std::expected<SafeTensors, Error> SafeTensors::parse(std::span<const std::byte> bytes) {
    std::uint64_t length = 0;
    if (bytes.size() < sizeof length) {
        return fail("the file is too short to be safetensors");
    }
    std::memcpy(&length, bytes.data(), sizeof length);
    if (length > kMaxHeader || length > bytes.size() - sizeof length) {
        return fail("the safetensors header is longer than the file or than 16 MiB");
    }
    const auto header_bytes = bytes.subspan(sizeof length, length);
    const auto data = bytes.subspan(sizeof length + length);
    const std::string_view text(reinterpret_cast<const char*>(header_bytes.data()), header_bytes.size());
    const Json header = Json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (!header.is_object()) {
        return fail("the safetensors header isn't a JSON object");
    }
    SafeTensors out;
    for (const auto& [name, entry] : header.items()) {
        if (name == "__metadata__") {
            if (!entry.is_object()) {
                return fail("__metadata__ isn't an object");
            }
            for (const auto& [key, value] : entry.items()) {
                if (!value.is_string()) {
                    return fail("__metadata__." + key + " isn't a string");
                }
                out.metadata.emplace(key, value.get<std::string>());
            }
            continue;
        }
        auto tensor = read_entry(name, entry, data);
        if (!tensor) {
            return std::unexpected(tensor.error());
        }
        if (!out.tensors.emplace(name, std::move(*tensor)).second) {
            return fail("tensor " + name + " appears twice");
        }
    }
    return out;
}

void SafeTensorsWriter::append(const std::string& name, std::string dtype, std::span<const std::byte> bytes,
                               std::vector<std::size_t> shape) {
    const std::size_t begin = data_.size();
    data_.insert(data_.end(), bytes.begin(), bytes.end());
    entries_.push_back({name, std::move(dtype), std::move(shape), begin, data_.size()});
}

void SafeTensorsWriter::add(const std::string& name, std::span<const float> values,
                            std::vector<std::size_t> shape) {
    append(name, "F32", std::as_bytes(values), std::move(shape));
}

void SafeTensorsWriter::add(const std::string& name, std::span<const std::int32_t> values,
                            std::vector<std::size_t> shape) {
    append(name, "I32", std::as_bytes(values), std::move(shape));
}

std::vector<std::byte> SafeTensorsWriter::take(const std::map<std::string, std::string>& metadata) {
    Json header = Json::object();
    if (!metadata.empty()) {
        header["__metadata__"] = metadata;
    }
    for (const auto& e : entries_) {
        header[e.name] = {{"dtype", e.dtype}, {"shape", e.shape}, {"data_offsets", {e.begin, e.end}}};
    }
    std::string text = header.dump();
    text.resize((text.size() + 7) / 8 * 8, ' ');  // so the data starts on an 8-byte boundary
    const std::uint64_t length = text.size();
    std::vector<std::byte> out(sizeof length + text.size() + data_.size());
    std::memcpy(out.data(), &length, sizeof length);
    std::memcpy(out.data() + sizeof length, text.data(), text.size());
    if (!data_.empty()) {
        std::memcpy(out.data() + sizeof length + text.size(), data_.data(), data_.size());
    }
    entries_.clear();
    data_.clear();
    return out;
}

std::expected<void, Error> SafeTensorsWriter::finish(const std::filesystem::path& path,
                                                     const std::map<std::string, std::string>& metadata) {
    const std::vector<std::byte> bytes = take(metadata);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
    if (!file) {
        return fail("couldn't write " + path.string());
    }
    return {};
}

}  // namespace tunvord::observe
