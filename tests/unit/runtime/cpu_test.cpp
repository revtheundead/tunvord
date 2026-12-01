#include "tunvord/runtime/cpu.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using tunvord::runtime::default_threads;

// A fake root with /sys CPU topology and cgroup files.
class FakeRoot {
  public:
    FakeRoot()
        : root_(fs::temp_directory_path() /
                ("tunvord-cpu-" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + "-" +
                 ::testing::UnitTest::GetInstance()->current_test_info()->name())) {
        fs::remove_all(root_);
    }
    FakeRoot(const FakeRoot&) = delete;
    FakeRoot& operator=(const FakeRoot&) = delete;
    FakeRoot(FakeRoot&&) = delete;
    FakeRoot& operator=(FakeRoot&&) = delete;
    ~FakeRoot() { fs::remove_all(root_); }

    void write(const std::string& rel, const std::string& text) const {
        const fs::path p = root_ / rel;
        fs::create_directories(p.parent_path());
        std::ofstream(p) << text << "\n";
    }
    // `cores` cores with two hyperthreads each: CPUs c and c + cores share core c.
    void hyperthreaded(int cores) const {
        for (int cpu = 0; cpu < 2 * cores; ++cpu) {
            const std::string dir = "sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
            write(dir + "physical_package_id", "0");
            write(dir + "core_id", std::to_string(cpu % cores));
        }
    }
    [[nodiscard]] const fs::path& path() const { return root_; }

  private:
    fs::path root_;
};

std::vector<int> range(int n) {
    std::vector<int> v(static_cast<std::size_t>(n));
    std::iota(v.begin(), v.end(), 0);
    return v;
}

TEST(DefaultThreads, CountsPhysicalCoresNotHyperthreads) {
    FakeRoot root;
    root.hyperthreaded(6);
    const auto d = default_threads(range(12), root.path());
    EXPECT_EQ(d.threads, 6U);
    EXPECT_FALSE(d.quota);
    EXPECT_EQ(d.source, "6 physical cores among 12 allowed CPUs");
}

TEST(DefaultThreads, OnlyTheAllowedCpusCount) {
    FakeRoot root;
    root.hyperthreaded(6);
    EXPECT_EQ(default_threads(std::vector<int>{0, 6, 1}, root.path()).threads, 2U);  // 0 and 6 share a core
}

TEST(DefaultThreads, ACgroupQuotaCapsThemAndTurnsSpinningOff) {
    FakeRoot root;
    root.hyperthreaded(6);
    root.write("proc/self/cgroup", "0::/box");
    root.write("sys/fs/cgroup/box/cpu.max", "250000 100000");
    const auto d = default_threads(range(12), root.path());
    EXPECT_EQ(d.threads, 2U);  // 2.5 CPUs, rounded down
    EXPECT_TRUE(d.quota);
    EXPECT_EQ(d.source, "the cgroup CPU quota of 2.5 CPUs");
}

TEST(DefaultThreads, NoQuotaWhenCpuMaxIsMax) {
    FakeRoot root;
    root.hyperthreaded(4);
    root.write("proc/self/cgroup", "0::/");
    root.write("sys/fs/cgroup/cpu.max", "max 100000");
    const auto d = default_threads(range(8), root.path());
    EXPECT_EQ(d.threads, 4U);
    EXPECT_FALSE(d.quota);
}

TEST(DefaultThreads, AQuotaBelowOneCpuStillGivesOneThread) {
    FakeRoot root;
    root.hyperthreaded(4);
    root.write("proc/self/cgroup", "0::/");
    root.write("sys/fs/cgroup/cpu.max", "50000 100000");
    EXPECT_EQ(default_threads(range(8), root.path()).threads, 1U);
}

TEST(DefaultThreads, WithoutTopologyEveryAllowedCpuCounts) {
    FakeRoot root;
    const auto d = default_threads(range(3), root.path());
    EXPECT_EQ(d.threads, 3U);
    EXPECT_EQ(d.source, "3 allowed CPUs (no core topology to read)");
}

TEST(DefaultThreads, ThisMachineGivesAtLeastOne) { EXPECT_GE(default_threads().threads, 1U); }

}  // namespace
