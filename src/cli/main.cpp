#include <cstdio>
#include <string_view>

#include "tunvord/cli/cli.hpp"
#include "tunvord/version.hpp"

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view{argv[1]} == "--version") {
        std::printf("tunvord %.*s\n", static_cast<int>(tunvord::version.size()), tunvord::version.data());
        return 0;
    }
    std::fputs(
        "tunvord: no commands yet. The engine arrives in later milestones.\nUsage: tunvord --version\n",
        stderr);
    return 2;
}
