// Control-vector files come from anywhere llama.cpp users share them: every file must load or be
// refused cleanly, and whatever loads must survive import, export and a second read unchanged.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

#include "tunvord/intervene/control_vector.hpp"
#include "use.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    namespace iv = tunvord::intervene;
    const auto read = iv::read_control_vector(std::as_bytes(std::span(data, size)));
    tunvord::fuzz::use(read);
    if (!read) {
        return 0;
    }
    const iv::Target target{"Qwen3-Tiny", "sha", 4, read->hidden(), 16};
    const auto loaded = iv::import_control_vector(*read, 1.0F, {}, target, "fuzz");
    if (!loaded) {
        return 0;
    }
    const auto exported = iv::export_control_vector(loaded->behaviour, target, read->model_hint);
    if (!exported) {
        std::abort();  // every imported op has a control-vector form
    }
    const auto bytes = iv::write_control_vector(exported->vector);
    const auto again = iv::read_control_vector(std::as_bytes(std::span(bytes.data(), bytes.size())));
    if (!again || again->directions != exported->vector.directions) {
        std::abort();
    }
    return 0;
}
