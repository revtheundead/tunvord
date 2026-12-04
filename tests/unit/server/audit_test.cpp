#include "tunvord/server/audit.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using tunvord::server::AuditLog;
using tunvord::server::Json;
using tunvord::server::verify_audit;

constexpr std::int64_t kDay = 86'400'000;

class Audit : public testing::Test {
  protected:
    void SetUp() override {
        const auto* info = testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() / ("tunvord-audit-" + std::string(info->name()));
        fs::remove_all(dir_);
    }
    void TearDown() override { fs::remove_all(dir_); }

    std::unique_ptr<AuditLog> open() {
        auto log = AuditLog::open(dir_, [this] { return now_; });
        EXPECT_TRUE(log) << log.error().message;
        return log ? std::move(*log) : nullptr;
    }
    void write(std::size_t n) {
        auto log = open();
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_TRUE(log->append({{"request_id", "r" + std::to_string(i)}, {"n", i}}));
        }
    }
    static std::string slurp(const fs::path& p) {
        std::ifstream in(p, std::ios::binary);
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }
    static void spit(const fs::path& p, const std::string& text) {
        std::ofstream(p, std::ios::binary | std::ios::trunc) << text;
    }
    [[nodiscard]] fs::path file(const std::string& day) const { return dir_ / ("audit-" + day + ".jsonl"); }

    fs::path dir_;
    std::int64_t now_ = 0;  // 1970-01-01
};

TEST_F(Audit, RecordsChainAcrossRestartsAndDays) {
    write(3);
    write(2);  // reopened: goes on in the same file
    now_ = kDay;
    write(1);
    now_ = 0;  // a clock that went back
    write(1);
    auto sum = verify_audit(dir_);
    ASSERT_TRUE(sum) << sum.error().message;
    EXPECT_EQ(sum->files, 2U);
    EXPECT_EQ(sum->records, 7U);
    EXPECT_EQ(sum->last_seq, 8U);  // two headers
    EXPECT_FALSE(sum->torn_end);
    std::ifstream in(file("1970-01-02"));
    std::string line;
    ASSERT_TRUE(std::getline(in, line));
    const Json header = Json::parse(line);
    EXPECT_EQ(header["previous_file"], "audit-1970-01-01.jsonl");
    ASSERT_TRUE(std::getline(in, line));
    EXPECT_TRUE(Json::parse(line)["time"].get<std::string>().starts_with("1970-01-02T00:00:00.000"));
}

TEST_F(Audit, AnyFlippedByteIsFound) {
    write(3);
    const auto path = file("1970-01-01");
    const std::string whole = slurp(path);
    for (std::size_t i = 0; i < whole.size(); ++i) {
        std::string bad = whole;
        bad[i] = static_cast<char>(bad[i] ^ 0x01);
        spit(path, bad);
        auto sum = verify_audit(dir_);
        // Only the very last newline can go unfound as an edit, and then the end is reported torn.
        EXPECT_TRUE(!sum || (i + 1 == whole.size() && sum->torn_end)) << "byte " << i;
    }
}

TEST_F(Audit, RemovedReorderedAndRepeatedLinesAreFound) {
    write(4);
    const auto path = file("1970-01-01");
    std::vector<std::string> lines;
    std::ifstream in(path);
    for (std::string l; std::getline(in, l);) {
        lines.push_back(l + "\n");
    }
    auto text = [](const std::vector<std::string>& ls) {
        std::string out;
        for (const auto& l : ls) {
            out += l;
        }
        return out;
    };
    auto removed = lines;
    removed.erase(removed.begin() + 2);
    auto swapped = lines;
    std::swap(swapped[1], swapped[2]);
    auto repeated = lines;
    repeated.push_back(lines.back());
    for (const auto& bad : {removed, swapped, repeated}) {
        spit(path, text(bad));
        EXPECT_FALSE(verify_audit(dir_));
        EXPECT_FALSE(AuditLog::open(dir_));  // and the server won't add to it
    }
    // What a chain can't show: lines cut off the end.
    lines.pop_back();
    spit(path, text(lines));
    EXPECT_TRUE(verify_audit(dir_));
}

TEST_F(Audit, AMissingFileIsFound) {
    for (int day = 0; day < 3; ++day) {
        now_ = day * kDay;
        write(1);
    }
    ASSERT_TRUE(verify_audit(dir_));
    fs::rename(file("1970-01-02"), dir_ / "elsewhere");
    EXPECT_FALSE(verify_audit(dir_));
    EXPECT_FALSE(verify_audit(dir_, true));
    fs::remove(file("1970-01-01"));
    EXPECT_FALSE(verify_audit(dir_));
    EXPECT_TRUE(verify_audit(dir_, true));  // only the oldest gone
}

TEST_F(Audit, AfterATornLineTheLogGoesOnInANewFile) {
    write(2);
    const auto path = file("1970-01-01");
    spit(path, slurp(path) + R"({"seq":3,"ti)");
    auto sum = verify_audit(dir_);
    ASSERT_TRUE(sum);
    EXPECT_TRUE(sum->torn_end);
    write(1);
    const auto second = file("1970-01-01.2");
    ASSERT_TRUE(fs::exists(second));
    sum = verify_audit(dir_);
    ASSERT_TRUE(sum) << sum.error().message;
    EXPECT_FALSE(sum->torn_end);
    EXPECT_EQ(sum->records, 3U);
    // The torn bytes are part of the record from now on.
    spit(path, slurp(path) + "x");
    EXPECT_FALSE(verify_audit(dir_));
}

TEST_F(Audit, TwoServersCannotShareALog) {
    auto first = open();
    EXPECT_FALSE(AuditLog::open(dir_));
}

TEST_F(Audit, AFailedWriteStopsTheLog) {
    auto log = open();
    ASSERT_TRUE(log->append({{"a", 1}}));
    fs::remove_all(dir_);
    now_ = kDay;  // the next record needs a new file, whose folder is gone
    EXPECT_FALSE(log->append({{"a", 2}}));
    EXPECT_TRUE(log->failed());
    now_ = 0;
    EXPECT_FALSE(log->append({{"a", 3}}));
}

TEST_F(Audit, AnEmptyOrMissingFolderDoesNotVerify) {
    EXPECT_FALSE(verify_audit(dir_));
    fs::create_directories(dir_);
    EXPECT_FALSE(verify_audit(dir_));
}

}  // namespace
