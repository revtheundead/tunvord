#pragma once

#include <cstddef>
#include <expected>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "tunvord/intervene/intervene.hpp"

// llama.cpp's control vectors: GGUF files with general.architecture "controlvector" and one F32
// tensor "direction.N" per layer. Their meaning follows llama.cpp exactly: direction.N is added to
// the residual stream after layer N (counted from 0), at every position, for 1 <= N <= n_layer - 1;
// direction.0 is refused, direction.<n_layer> is read but never applied, and a larger N is refused.
// Unlike llama.cpp, a direction holding a NaN or an infinity is refused too.
// A scale multiplies the file's vectors, and a layer range [start, end] keeps only those layers.
// Files are untrusted: the GGUF reader checks every size and offset.
namespace tunvord::intervene {

struct ControlVector {
    std::string model_hint;  // the architecture it was made for, as llama.cpp writes it ("qwen3")
    // By layer N, each `hidden` floats.
    std::map<std::size_t, std::vector<float>> directions;

    [[nodiscard]] std::size_t hidden() const;
};

// Reads a control-vector GGUF. Checks what llama.cpp checks when it loads one, except the layer
// count, which needs the model (import_control_vector checks it).
[[nodiscard]] std::expected<ControlVector, Error> read_control_vector(std::span<const std::byte> bytes);

// Writes the GGUF as llama.cpp's cvector-generator does: version 3, the architecture, model hint
// and layer count, then direction.N in ascending N, each F32 and aligned to 32 bytes.
[[nodiscard]] std::string write_control_vector(const ControlVector& vector);

struct LayerRange {
    std::size_t start = 0;  // 0: from layer 1, as llama.cpp's default
    std::size_t end = 0;    // 0: to the last layer
};

// A behaviour that does what llama.cpp does with the file: one `vector` op per applied layer, in
// ascending layer order, each on every position and scaled by `scale`.
[[nodiscard]] std::expected<Loaded, Error> import_control_vector(const ControlVector& vector, float scale,
                                                                 LayerRange range, const Target& target,
                                                                 std::string name);

// The control vector a behaviour amounts to, for llama.cpp: per layer, the sum of what its
// `vector` and `concept` ops add. Other ops have no control-vector form and are refused. An op
// that covers fewer positions than llama.cpp would apply it to is kept, with a warning.
struct Exported {
    ControlVector vector;
    std::vector<std::string> warnings;
};
[[nodiscard]] std::expected<Exported, Error> export_control_vector(const Behaviour& behaviour,
                                                                   const Target& target,
                                                                   std::string model_hint);

}  // namespace tunvord::intervene
