#include "tunvord/cli/offline.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

#include "tunvord/monitor/probe.hpp"
#include "tunvord/observe/safetensors.hpp"
#include "tunvord/server/sha256.hpp"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

// An optional's value. Throws, failing the test, when it has none.
template <typename T>
T get(const std::optional<T>& o) {
    if (!o) {
        throw std::runtime_error("no value");
    }
    return *o;
}

std::string slurp(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

class Offline : public testing::Test {
  protected:
    void SetUp() override {
        dir_ = fs::path(testing::TempDir()) /
               (std::string("offline_") + testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::remove_all(dir_);
        fs::create_directories(dir_);
        std::ofstream(dir_ / "in.jsonl") << R"({"id":"a","label":0,"text":"the quick brown fox"})" << "\n"
                                         << R"({"id":2,"messages":[{"role":"user","content":"hello"}]})"
                                         << "\n";
    }
    void TearDown() override { fs::remove_all(dir_); }

    // A probe on layer 1 with a threshold for `model_sha256`.
    void write_probe(const std::string& model_sha256, bool thinking = false) {
        const json manifest = {{"schema_version", 1},
                               {"name", "tiny"},
                               {"layer", 1},
                               {"window", 2},
                               {"skip", 1},
                               {"pooling", "window_max"},
                               {"base_model", "tiny"},
                               {"scorer_sha256", "00"},
                               {"training", nullptr},
                               {"calibration",
                                {{"threshold", -1e6},
                                 {"target_fpr", 0.01},
                                 {"benign", 300},
                                 {"benign_above", 0},
                                 {"attacks", 10},
                                 {"method", "test"},
                                 {"data_sha256", "00"},
                                 {"model_sha256", model_sha256},
                                 {"enable_thinking", thinking}}}};
        tunvord::observe::SafeTensorsWriter w;
        w.add("weights", std::vector<float>(64, 0.125F), {64});
        w.add("bias", std::vector<float>{1.0F}, {1});
        ASSERT_TRUE(w.finish(dir_ / "probe", {{"tunvord.probe", manifest.dump()}}));
    }

    int run(std::string_view command, std::vector<std::string> args) {
        args.insert(args.end(), {"--model", model_, "--input", path("in.jsonl"), "--ctx-size", "128"});
        const std::vector<std::string_view> views(args.begin(), args.end());
        return tunvord::cli::offline_command(command, views);
    }
    [[nodiscard]] std::string path(const std::string& name) const { return (dir_ / name).string(); }

    fs::path dir_;
    std::string model_ = std::string(TUNVORD_FIXTURES) + "/tiny-qwen3-q8_0.gguf";
};

TEST_F(Offline, ScoresMatchTheCapturedResidualsAndCarryTheServingConfig) {
    write_probe(*tunvord::server::sha256_file(model_));
    ASSERT_EQ(run("score", {"--probe", path("probe"), "--output", path("scores.jsonl")}), 0);
    ASSERT_EQ(run("capture", {"--layers", "0,1", "--output", path("capture")}), 0);

    std::istringstream lines(slurp(dir_ / "scores.jsonl"));
    std::string line;
    ASSERT_TRUE(std::getline(lines, line));
    const json meta = json::parse(line)["metadata"];
    EXPECT_EQ(meta["engine"], "tunvord");
    EXPECT_EQ(meta["revision"], *tunvord::server::sha256_file(model_));
    EXPECT_EQ(meta["layer"], 1);

    const json manifest = json::parse(slurp(dir_ / "capture" / "manifest.json"));
    ASSERT_EQ(manifest["shards"].size(), 1U);
    const std::string shard = slurp(dir_ / "capture" / manifest["shards"][0]["file"].get<std::string>());
    auto file = tunvord::observe::SafeTensors::parse(std::as_bytes(std::span(shard)));
    ASSERT_TRUE(file);
    const auto probe =
        std::make_shared<const tunvord::monitor::Probe>(*tunvord::monitor::Probe::load(dir_ / "probe"));
    for (std::size_t i = 0; i < 2; ++i) {
        ASSERT_TRUE(std::getline(lines, line));
        const json row = json::parse(line);
        EXPECT_EQ(row["id"], manifest["examples"][i]["id"]);
        EXPECT_TRUE(row["flagged"].get<bool>());
        const auto values = *file->tensors.at(std::to_string(i) + ".layer1").floats();
        ASSERT_EQ(values.size(), row["tokens"].get<std::size_t>() * 64);
        tunvord::monitor::ProbeScorer scorer(probe);
        for (std::size_t t = 0; t < values.size() / 64; ++t) {
            scorer.residual(1, t, std::span(values).subspan(t * 64, 64));
        }
        EXPECT_EQ(get(scorer.score()).value, row["score"].get<float>());
    }
}

TEST_F(Offline, AProbeForAnotherModelFileScoresWithoutAThreshold) {
    write_probe("a different file");
    ASSERT_EQ(run("score", {"--probe", path("probe"), "--output", path("scores.jsonl")}), 0);
    EXPECT_EQ(slurp(dir_ / "scores.jsonl").find("flagged"), std::string::npos);
}

TEST_F(Offline, TheOtherThinkingModeIsRefused) {
    write_probe(*tunvord::server::sha256_file(model_), /*thinking=*/true);
    EXPECT_EQ(run("score", {"--probe", path("probe"), "--output", path("scores.jsonl")}), 1);
}

TEST_F(Offline, UsageErrorsExitWithTwo) {
    EXPECT_EQ(run("capture", {"--output", path("c")}), 2);
    EXPECT_EQ(run("capture", {"--layers", "0,x", "--output", path("c")}), 2);
    EXPECT_EQ(run("capture", {"--layers", "0,0", "--output", path("c")}), 2);
    EXPECT_EQ(run("capture", {"--layers", "99", "--output", path("c")}), 2);
    EXPECT_EQ(run("score", {"--output", path("s")}), 2);
    EXPECT_EQ(run("score", {"--probe", "p"}), 2);
}

}  // namespace
