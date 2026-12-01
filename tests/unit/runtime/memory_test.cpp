#include "tunvord/runtime/memory.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>

namespace {

namespace fs = std::filesystem;
using tunvord::runtime::MemoryAsk;
using tunvord::runtime::MemoryLimit;
using tunvord::runtime::MemoryNeeds;
using tunvord::runtime::plan_memory;

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;

// Qwen3-0.6B's shape: 28 layers x 8 KV heads x 128 dims, F16 keys and values, 151936 logits.
MemoryNeeds qwen3_0_6b(std::uint64_t model_bytes) {
    return {model_bytes, 2ULL * 28 * 8 * 128 * 2, 151936ULL * 4, 40960};
}

TEST(MemoryPlan, DefaultsWhenThereIsRoom) {
    auto p = plan_memory(qwen3_0_6b(640 * kMiB), {}, MemoryLimit{16384 * kMiB, "MemAvailable"});
    ASSERT_TRUE(p) << p.error().message;
    EXPECT_EQ(p->context, 4096U);
    EXPECT_EQ(p->streams, 4U);
    EXPECT_EQ(p->kv_tokens, 16384U);
}

// A Q8_0 Qwen3-0.6B in 1 GB, as on a Raspberry Pi 3: streams go first, then context halves.
TEST(MemoryPlan, ShrinksStreamsThenContextToFitOneGigabyte) {
    auto p = plan_memory(qwen3_0_6b(640 * kMiB), {}, MemoryLimit{1024 * kMiB, "the cgroup's memory.max"});
    ASSERT_TRUE(p) << p.error().message;
    EXPECT_EQ(p->streams, 1U);
    EXPECT_EQ(p->context, 2048U);  // 224 MiB of KV in the ~237 MiB left
    EXPECT_LE(p->kv_bytes + p->streams * 151936 * 4, p->budget_bytes);
    EXPECT_NE(p->reason.find("would not fit"), std::string::npos) << p->reason;
    EXPECT_NE(p->reason.find("memory.max"), std::string::npos) << p->reason;
}

TEST(MemoryPlan, GivenValuesAreKeptOrRefused) {
    const MemoryLimit gig{1024 * kMiB, "the cgroup's memory.max"};
    auto ctx = plan_memory(qwen3_0_6b(640 * kMiB), MemoryAsk{.context = 1024}, gig);
    ASSERT_TRUE(ctx);
    EXPECT_EQ(ctx->context, 1024U);  // kept; streams shrink around it
    EXPECT_EQ(ctx->streams, 2U);
    auto too_big = plan_memory(qwen3_0_6b(640 * kMiB), MemoryAsk{.context = 4096, .streams = 2}, gig);
    ASSERT_FALSE(too_big);
    EXPECT_NE(too_big.error().message.find("--ctx-size, --max-streams"), std::string::npos)
        << too_big.error().message;
}

TEST(MemoryPlan, RefusesWhenEvenTheSmallestConfigurationDoesNotFit) {
    auto model = plan_memory(qwen3_0_6b(1500 * kMiB), {}, MemoryLimit{1024 * kMiB, "MemAvailable"});
    ASSERT_FALSE(model);
    EXPECT_NE(model.error().message.find("smaller quantisation"), std::string::npos) << model.error().message;
    auto tight = plan_memory(qwen3_0_6b(840 * kMiB), {}, MemoryLimit{1024 * kMiB, "MemAvailable"});
    ASSERT_FALSE(tight);
    EXPECT_NE(tight.error().message.find("smallest configuration"), std::string::npos)
        << tight.error().message;
}

TEST(MemoryPlan, NoLimitKeepsTheConfiguration) {
    auto p = plan_memory(qwen3_0_6b(640 * kMiB), {}, std::nullopt);
    ASSERT_TRUE(p);
    EXPECT_EQ(p->streams, 4U);
    EXPECT_NE(p->reason.find("no memory limit"), std::string::npos);
}

TEST(MemoryPlan, ContextIsCappedByTheModel) {
    auto needs = qwen3_0_6b(640 * kMiB);
    needs.model_context = 128;
    EXPECT_EQ(plan_memory(needs, {}, std::nullopt)->context, 128U);
}

class FakeProc {
  public:
    FakeProc()
        : root_(fs::temp_directory_path() /
                ("tunvord-mem-" +
                 std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()))) {
        fs::remove_all(root_);
    }
    FakeProc(const FakeProc&) = delete;
    FakeProc& operator=(const FakeProc&) = delete;
    FakeProc(FakeProc&&) = delete;
    FakeProc& operator=(FakeProc&&) = delete;
    ~FakeProc() { fs::remove_all(root_); }
    void write(const std::string& rel, const std::string& text) const {
        fs::create_directories((root_ / rel).parent_path());
        std::ofstream(root_ / rel) << text;
    }
    [[nodiscard]] const fs::path& path() const { return root_; }

  private:
    fs::path root_;
};

TEST(MemoryLimit, TheSmallerOfTheCgroupCapAndAvailableMemory) {
    FakeProc root;
    root.write("proc/meminfo", "MemTotal:       16000000 kB\nMemFree:  100 kB\nMemAvailable:   8000000 kB\n");
    root.write("proc/self/cgroup", "0::/box\n");
    root.write("sys/fs/cgroup/box/memory.max", "1073741824\n");
    const auto cgroup = tunvord::runtime::memory_limit(root.path()).value_or(MemoryLimit{});
    EXPECT_EQ(cgroup.bytes, 1073741824U);
    EXPECT_EQ(cgroup.source, "the cgroup's memory.max");

    root.write("sys/fs/cgroup/box/memory.max", "max\n");
    const auto available = tunvord::runtime::memory_limit(root.path()).value_or(MemoryLimit{});
    EXPECT_EQ(available.bytes, 8000000ULL * 1024);
    EXPECT_EQ(available.source, "MemAvailable");
}

TEST(MemoryLimit, NothingReadableMeansNoLimit) {
    FakeProc root;
    EXPECT_FALSE(tunvord::runtime::memory_limit(root.path()));
}

}  // namespace
