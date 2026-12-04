#include "tunvord/cli/cli.hpp"

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <vector>

namespace {

int run(std::vector<std::string_view> args) { return tunvord::cli::run(args); }

TEST(Cli, UsageErrorsExitWithTwo) {
    EXPECT_EQ(run({}), 2);
    EXPECT_EQ(run({"frobnicate"}), 2);
    EXPECT_EQ(run({"serve"}), 2);                                   // --model is required
    EXPECT_EQ(run({"serve", "--model"}), 2);                        // with no value
    EXPECT_EQ(run({"serve", "--model", "m.gguf", "--nope"}), 2);    // unknown option
    EXPECT_EQ(run({"serve", "--model=m.gguf", "--port", "x"}), 2);  // not a number
    EXPECT_EQ(run({"serve", "--model=m.gguf", "--port=70000"}), 2);
    EXPECT_EQ(run({"serve", "--model=m.gguf", "--thinking=maybe"}), 2);
    EXPECT_EQ(run({"serve", "--model=m.gguf", "--kv-type", "q8"}), 2);
    EXPECT_EQ(run({"serve", "--model=m.gguf", "--threads", "0"}), 2);
    EXPECT_EQ(run({"serve", "--model=m.gguf", "--spin", "sometimes"}), 2);
    EXPECT_EQ(run({"serve", "--model=m.gguf", "--isa", "sse9"}), 2);
}

TEST(Cli, AuditAndMonitorMistakes) {
    EXPECT_EQ(run({"audit"}), 2);
    EXPECT_EQ(run({"audit", "check", "dir"}), 2);
    EXPECT_EQ(run({"audit", "verify", "/nowhere/audit"}), 1);
    EXPECT_EQ(run({"audit", "--help"}), 0);
    const std::string model = std::string(TUNVORD_FIXTURES) + "/tiny-qwen3-q8_0.gguf";
    EXPECT_EQ(run({"serve", "--model", model, "--audit-prompts"}), 2);
    EXPECT_EQ(run({"serve", "--model", model, "--audit-dir", "x", "--audit-prompts", "--audit-no-text"}), 2);
}

TEST(Cli, HelpExitsWithZero) { EXPECT_EQ(run({"serve", "--help"}), 0); }

}  // namespace
