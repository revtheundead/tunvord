// Which kernel table runs: the best this CPU has, unless set_isa chose another.
#include <array>
#include <atomic>

#if defined(__aarch64__)
#include <sys/auxv.h>
#endif

#include "tables.hpp"

namespace tunvord::kernels {

namespace {

constexpr Table kScalar{};
#if defined(__x86_64__)
constexpr Table kAvx2{.isa = Isa::avx2,
                      .q8_0_rows = q8_0_rows_avx2,
                      .q4_k_rows = q4_k_rows_avx2,
                      .q6_k_rows = q6_k_rows_avx2,
                      .bf16_rows = bf16_rows_avx2,
                      .dot_f32 = dot_f32_avx2,
                      .dot_f16 = dot_f16_avx2,
                      .add_f32 = add_f32_avx2,
                      .add_f16 = add_f16_avx2};
#endif
#if defined(__aarch64__)
constexpr Table kNeon{.isa = Isa::neon,
                      .q8_0_rows = q8_0_rows_neon,
                      .q4_k_rows = q4_k_rows_neon,
                      .q6_k_rows = q6_k_rows_neon,
                      .bf16_rows = bf16_rows_neon,
                      .dot_f32 = dot_f32_neon,
                      .dot_f16 = dot_f16_neon,
                      .add_f32 = add_f32_neon,
                      .add_f16 = add_f16_neon};
constexpr Table kNeonDot{.isa = Isa::neon_dot,
                         .q8_0_rows = q8_0_rows_neon_dot,
                         .q4_k_rows = q4_k_rows_neon_dot,
                         .q6_k_rows = q6_k_rows_neon_dot,
                         .bf16_rows = bf16_rows_neon,
                         .dot_f32 = dot_f32_neon,
                         .dot_f16 = dot_f16_neon,
                         .add_f32 = add_f32_neon,
                         .add_f16 = add_f16_neon};
constexpr unsigned long kHwcapDot = 1UL << 20;  // HWCAP_ASIMDDP
#endif

// The table for an instruction set, or null if this CPU doesn't have it.
const Table* table(Isa isa) noexcept {
    switch (isa) {
        case Isa::scalar:
            return &kScalar;
#if defined(__x86_64__)
        case Isa::avx2:
            // These also check that the operating system saves the wide registers.
            if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                __builtin_cpu_supports("f16c")) {
                return &kAvx2;
            }
            break;
#endif
#if defined(__aarch64__)
        case Isa::neon:
            return &kNeon;  // part of every Armv8-A core
        case Isa::neon_dot:
            if ((getauxval(AT_HWCAP) & kHwcapDot) != 0) {
                return &kNeonDot;
            }
            break;
#endif
        default:
            break;  // another architecture's
    }
    return nullptr;
}

const Table* best() noexcept {
    for (const Isa isa : {Isa::avx2, Isa::neon_dot, Isa::neon}) {
        if (const Table* t = table(isa)) {
            return t;
        }
    }
    return &kScalar;
}

std::atomic<const Table*>& active() noexcept {
    static std::atomic<const Table*> current{best()};
    return current;
}

}  // namespace

const Table& active_table() noexcept { return *active().load(std::memory_order_relaxed); }

Isa active_isa() noexcept { return active_table().isa; }

Isa best_isa() noexcept { return best()->isa; }

bool set_isa(Isa isa) noexcept {
    const Table* t = table(isa);
    if (t == nullptr) {
        return false;
    }
    active().store(t, std::memory_order_relaxed);
    return true;
}

const char* isa_name(Isa isa) noexcept {
    switch (isa) {
        case Isa::scalar:
            return "scalar";
        case Isa::avx2:
            return "avx2";
        case Isa::neon:
            return "neon";
        case Isa::neon_dot:
            return "neon-dot";
    }
    return "scalar";
}

std::optional<Isa> isa_from_name(std::string_view name) noexcept {
    for (const Isa isa : {Isa::scalar, Isa::avx2, Isa::neon, Isa::neon_dot}) {
        if (name == isa_name(isa)) {
            return isa;
        }
    }
    return std::nullopt;
}

}  // namespace tunvord::kernels
