// Every C++23 feature on the project's feature list must compile and work on all four
// toolchains: GCC 14, the Clang test lane, the Alpine Clang release lane and zig cc. A feature
// joins the list only after it passes here on all four. scripts/check_cxx_features.py keeps
// features off the list out of the code.
#include <bit>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <utility>
#include <version>

static_assert(__cpp_lib_expected >= 202211L, "std::expected with monadic operations is required");
static_assert(__cpp_lib_unreachable >= 202202L, "std::unreachable is required");
static_assert(__cpp_lib_to_underlying >= 202102L, "std::to_underlying is required");
static_assert(__cpp_lib_byteswap >= 202110L, "std::byteswap is required");

namespace {

enum class Kind : std::uint8_t { a = 1, b = 2 };

std::expected<int, Kind> parse(int value) {
    if (value < 0) {
        return std::unexpected(Kind::b);
    }
    return value;
}

int name_length(Kind kind) {
    switch (kind) {
        case Kind::a:
            return 1;
        case Kind::b:
            return 2;
    }
    std::unreachable();
}

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        static_cast<void>(std::fprintf(stderr, "FAIL: %s\n", what));
        ++failures;
    }
}

}  // namespace

int main() {
    const auto chained = parse(3).and_then([](int v) { return parse(v + 1); });
    check(chained.has_value() && *chained == 4, "expected and_then");
    check(parse(-1).error() == Kind::b, "expected error");
    check(parse(-1).transform_error([](Kind k) { return std::to_underlying(k); }).error() == 2,
          "expected transform_error");
    check(name_length(Kind::a) == 1, "unreachable after an exhaustive switch");
    check(std::byteswap(std::uint32_t{0x01020304U}) == 0x04030201U, "byteswap");
    if (failures == 0) {
        static_cast<void>(std::puts("C++23 feature list: all features work"));
    }
    return failures == 0 ? 0 : 1;
}
