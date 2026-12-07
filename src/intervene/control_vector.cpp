#include "tunvord/intervene/control_vector.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

#include "tunvord/gguf/gguf.hpp"

namespace tunvord::intervene {

namespace {

std::unexpected<Error> fail(std::string message) { return std::unexpected(Error{std::move(message)}); }

constexpr std::size_t kAlignment = 32;  // GGUF's default, which cvector-generator keeps
constexpr std::size_t kMaxLayers = 4096;
constexpr std::size_t kMaxHidden = 1 << 16;

// GGUF stores little-endian; every platform tunvord targets is little-endian.
static_assert(std::endian::native == std::endian::little);

template <typename T>
void put(std::string& out, T value) {
    const auto bytes = std::bit_cast<std::array<char, sizeof(T)>>(value);
    out.append(bytes.data(), bytes.size());
}

void put_string(std::string& out, std::string_view s) {
    put<std::uint64_t>(out, s.size());
    out.append(s);
}

void pad(std::string& out) {
    while (out.size() % kAlignment != 0) {
        out.push_back('\0');
    }
}

}  // namespace

std::size_t ControlVector::hidden() const {
    return directions.empty() ? 0 : directions.begin()->second.size();
}

std::expected<ControlVector, Error> read_control_vector(std::span<const std::byte> bytes) {
    auto file = gguf::File::parse(bytes);
    if (!file) {
        return fail("not a readable GGUF file: " + file.error().message);
    }
    ControlVector out;
    auto arch = file->get_string("general.architecture");
    if (!arch || *arch != "controlvector") {
        return fail("not a control vector: general.architecture isn't \"controlvector\"");
    }
    if (auto hint = file->get_string("controlvector.model_hint")) {
        out.model_hint = std::string(*hint);
    }
    if (file->tensors().empty()) {
        return fail("the control vector has no direction tensors");
    }
    for (const auto& t : file->tensors()) {
        const std::string_view name = t.name;
        constexpr std::string_view prefix = "direction.";
        std::size_t layer = 0;
        const char* first = name.data() + prefix.size();
        const char* last = name.data() + name.size();
        if (!name.starts_with(prefix) || name.size() == prefix.size()) {
            return fail("tensor \"" + std::string(name) + "\" isn't direction.N");
        }
        const auto [ptr, ec] = std::from_chars(first, last, layer);
        if (ec != std::errc() || ptr != last) {
            return fail("tensor \"" + std::string(name) + "\" has no layer number");
        }
        if (layer == 0) {
            return fail("direction.0 isn't valid: llama.cpp counts a control vector's layers from 1");
        }
        if (layer > kMaxLayers) {
            return fail("tensor \"" + std::string(name) + "\" names a layer past " +
                        std::to_string(kMaxLayers));
        }
        if (t.type != gguf::TensorType::f32) {
            return fail("direction." + std::to_string(layer) + " must be F32, as llama.cpp requires");
        }
        if (t.shape.size() != 1) {
            return fail("direction." + std::to_string(layer) + " must be one-dimensional");
        }
        const std::uint64_t n = t.shape[0];
        if (n == 0 || n > kMaxHidden) {
            return fail("direction." + std::to_string(layer) + " has " + std::to_string(n) + " values");
        }
        if (!out.directions.empty() && n != out.hidden()) {
            return fail("direction." + std::to_string(layer) + " has " + std::to_string(n) +
                        " values, the others " + std::to_string(out.hidden()));
        }
        if (out.directions.contains(layer)) {
            return fail("direction." + std::to_string(layer) + " appears twice");
        }
        std::vector<float> values(n);
        std::memcpy(values.data(), t.data.data(), n * sizeof(float));
        // As a behaviour's tensors: a NaN or infinity would turn every reply into nonsense.
        if (!std::ranges::all_of(values, [](float v) { return std::isfinite(v); })) {
            return fail("direction." + std::to_string(layer) + " holds a value that isn't a finite number");
        }
        out.directions.emplace(layer, std::move(values));
    }
    return out;
}

std::string write_control_vector(const ControlVector& vector) {
    std::string out;
    out.append("GGUF");
    put<std::uint32_t>(out, 3);
    put<std::int64_t>(out, static_cast<std::int64_t>(vector.directions.size()));
    put<std::int64_t>(out, 3);
    put_string(out, "general.architecture");
    put<std::uint32_t>(out, static_cast<std::uint32_t>(gguf::ValueType::string));
    put_string(out, "controlvector");
    put_string(out, "controlvector.model_hint");
    put<std::uint32_t>(out, static_cast<std::uint32_t>(gguf::ValueType::string));
    put_string(out, vector.model_hint);
    put_string(out, "controlvector.layer_count");
    put<std::uint32_t>(out, static_cast<std::uint32_t>(gguf::ValueType::i32));
    put<std::int32_t>(out, static_cast<std::int32_t>(vector.directions.size()));
    std::uint64_t offset = 0;
    for (const auto& [layer, values] : vector.directions) {
        put_string(out, "direction." + std::to_string(layer));
        put<std::uint32_t>(out, 1);
        put<std::int64_t>(out, static_cast<std::int64_t>(values.size()));
        put<std::uint32_t>(out, static_cast<std::uint32_t>(gguf::TensorType::f32));
        put<std::uint64_t>(out, offset);
        const std::uint64_t size = values.size() * sizeof(float);
        offset += (size + kAlignment - 1) / kAlignment * kAlignment;
    }
    pad(out);
    for (const auto& [layer, values] : vector.directions) {
        out.append(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        pad(out);
    }
    return out;
}

std::expected<Loaded, Error> import_control_vector(const ControlVector& vector, float scale, LayerRange range,
                                                   const Target& target, std::string name) {
    if (vector.hidden() != target.hidden) {
        return fail("the control vector has " + std::to_string(vector.hidden()) +
                    " values per layer; this model's hidden size is " + std::to_string(target.hidden));
    }
    const std::size_t start = range.start == 0 ? 1 : range.start;
    const std::size_t end = range.end == 0 ? target.layers : range.end;
    if (end < start) {
        return fail("the layer range " + std::to_string(start) + " to " + std::to_string(end) + " is empty");
    }
    Loaded out;
    out.behaviour.name = std::move(name);
    out.behaviour.base_model = target.base_model;
    out.behaviour.model_sha256 = target.model_sha256;
    out.behaviour.provenance = {{"from", "llama.cpp control vector"},
                                {"model_hint", vector.model_hint},
                                {"scale", scale},
                                {"layer_range", {start, end}}};
    for (const auto& [layer, values] : vector.directions) {
        if (layer > target.layers) {
            return fail("direction." + std::to_string(layer) + " is past this model's " +
                        std::to_string(target.layers) + " layers");
        }
        if (layer == target.layers) {
            out.warnings.push_back("direction." + std::to_string(layer) +
                                   " is after the last layer, so llama.cpp never applies it; it is left out");
            continue;
        }
        if (layer < start || layer > end) {
            continue;
        }
        auto op = std::make_shared<VectorOp>(layer, values, scale);
        op->schedule.segment = Segment::all;
        out.behaviour.ops.push_back(std::move(op));
    }
    if (out.behaviour.ops.empty()) {
        return fail("no layer of the control vector is in the range " + std::to_string(start) + " to " +
                    std::to_string(end));
    }
    if (out.behaviour.ops.size() > kMaxOps) {
        return fail("the control vector applies to " + std::to_string(out.behaviour.ops.size()) +
                    " layers; a behaviour holds at most " + std::to_string(kMaxOps) + " ops");
    }
    // A control vector names only an architecture ("qwen3"), so that is all there is to check.
    std::string base;
    for (char c : target.base_model) {
        base.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
    }
    if (!vector.model_hint.empty() && !base.empty() && !base.starts_with(vector.model_hint)) {
        out.warnings.push_back("made for a " + vector.model_hint + " model, not " + target.base_model);
    }
    return out;
}

std::expected<Exported, Error> export_control_vector(const Behaviour& behaviour, const Target& target,
                                                     std::string model_hint) {
    Exported out;
    out.vector.model_hint = std::move(model_hint);
    for (std::size_t i = 0; i < behaviour.ops.size(); ++i) {
        const Op& op = *behaviour.ops[i];
        const std::string where = "op " + std::to_string(i + 1) + " (" + std::string(op.name()) + ")";
        if (op.name() != "vector" && op.name() != "concept") {
            return fail(where +
                        " has no control-vector form: only vector and concept ops add a fixed vector");
        }
        const auto sites = op.sites();
        const std::size_t layer = sites.front().layer;
        if (layer == 0 || layer >= target.layers) {
            return fail(where + " writes after layer " + std::to_string(layer) +
                        "; a control vector covers layers 1 to " + std::to_string(target.layers - 1));
        }
        const auto params = op.params();
        const auto tensors = op.tensors();
        std::vector<float> add;
        if (op.name() == "vector") {
            const float scale = params.at("scale").get<float>();
            for (float v : tensors.at("vector")) {
                add.push_back(scale * v);
            }
        } else {
            // As ConceptOp::apply computes it.
            const float scale = params.at("strength").get<float>() * params.at("norm").get<float>();
            for (float v : tensors.at("direction")) {
                add.push_back(scale * v);
            }
        }
        if (add.size() != target.hidden) {
            return fail(where + " has " + std::to_string(add.size()) + " values, not " +
                        std::to_string(target.hidden));
        }
        const auto& s = op.schedule;
        if (s.segment != Segment::all || s.begin != 0 || s.end || s.every_n != 1 || s.fraction < 1.0) {
            out.warnings.push_back(where + " runs on " + std::string(to_string(s.segment)) +
                                   " positions here; llama.cpp applies a control vector to every position");
        }
        auto [it, fresh] = out.vector.directions.try_emplace(layer, std::move(add));
        if (!fresh) {
            for (std::size_t k = 0; k < it->second.size(); ++k) {
                it->second[k] += add[k];  // NOLINT(bugprone-use-after-move): only moved when inserted
            }
        }
    }
    if (out.vector.directions.empty()) {
        return fail("the behaviour has no ops");
    }
    return out;
}

}  // namespace tunvord::intervene
