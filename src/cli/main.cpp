#include <cstdio>
#include <exception>
#include <string_view>
#include <vector>

#include "tunvord/cli/cli.hpp"

int main(int argc, char** argv) {
    try {
        const std::vector<std::string_view> args(argv + 1, argv + argc);
        return tunvord::cli::run(args);
    } catch (const std::exception& e) {
        (void)std::fprintf(stderr, "tunvord: %s\n", e.what());
        return 1;
    }
}
