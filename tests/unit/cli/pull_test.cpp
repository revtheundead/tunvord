// tunvord pull against a local HTTP server standing in for Hugging Face.
#include "tunvord/cli/pull.hpp"

#include <httplib.h>

#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <thread>

#include "tunvord/server/sha256.hpp"

namespace {

namespace fs = std::filesystem;
using tunvord::cli::CatalogEntry;
using tunvord::cli::PullOptions;

std::string sha_of(const std::string& s) {
    tunvord::server::Sha256 h;
    h.update(s.data(), s.size());
    return h.hex();
}

std::string read(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Serves one file at /org/repo/resolve/rev/model.gguf, honouring Range unless told not to.
class FakeHub {
  public:
    explicit FakeHub(std::string content) : content_(std::move(content)) {
        server_.Get(
            "/org/repo/resolve/rev/model.gguf", [this](const httplib::Request&, httplib::Response& res) {
                ++requests_;
                if (honour_range_) {
                    res.set_content(content_, "application/octet-stream");  // httplib answers Range with 206
                } else {
                    // A chunked body has no length, so httplib can't apply Range: the whole file, as 200.
                    res.set_chunked_content_provider("application/octet-stream",
                                                     [this](std::size_t, httplib::DataSink& sink) {
                                                         sink.write(content_.data(), content_.size());
                                                         sink.done();
                                                         return true;
                                                     });
                }
            });
        port_ = server_.bind_to_any_port("127.0.0.1");
        thread_ = std::thread([this] { server_.listen_after_bind(); });
        server_.wait_until_ready();
    }
    FakeHub(const FakeHub&) = delete;
    FakeHub& operator=(const FakeHub&) = delete;
    FakeHub(FakeHub&&) = delete;
    FakeHub& operator=(FakeHub&&) = delete;
    ~FakeHub() {
        server_.stop();
        thread_.join();
    }

    [[nodiscard]] std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }
    void ignore_range() { honour_range_ = false; }
    [[nodiscard]] int requests() const { return requests_; }

  private:
    std::string content_;
    httplib::Server server_;
    int port_ = 0;
    bool honour_range_ = true;
    std::atomic<int> requests_{0};
    std::thread thread_;
};

class Pull : public ::testing::Test {
  protected:
    void SetUp() override {
        dir_ =
            fs::temp_directory_path() /
            ("tunvord-pull-" + std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
        fs::remove_all(dir_);
        content_ = std::string(300'000, 'm') + "end";
        sha_ = sha_of(content_);
        entry_ = CatalogEntry{"test-model", "org/repo", "rev", "model.gguf", content_.size(), sha_, "MIT"};
    }
    void TearDown() override { fs::remove_all(dir_); }

    [[nodiscard]] PullOptions options(const FakeHub& hub) const {
        PullOptions o;
        o.dir = dir_;
        o.base_url = hub.url();
        return o;
    }

    fs::path dir_;
    std::string content_;
    std::string sha_;
    CatalogEntry entry_;
};

TEST_F(Pull, DownloadsChecksAndRenames) {
    FakeHub hub(content_);
    auto path = tunvord::cli::pull(entry_, options(hub));
    ASSERT_TRUE(path) << path.error().message;
    EXPECT_EQ(*path, dir_ / "test-model.gguf");
    EXPECT_EQ(read(*path), content_);
    EXPECT_FALSE(fs::exists(dir_ / "test-model.gguf.part"));
    // A second pull finds the checked file and downloads nothing.
    ASSERT_TRUE(tunvord::cli::pull(entry_, options(hub)));
    EXPECT_EQ(hub.requests(), 1);
}

TEST_F(Pull, ResumesFromAPartFile) {
    FakeHub hub(content_);
    fs::create_directories(dir_);
    std::ofstream(dir_ / "test-model.gguf.part", std::ios::binary) << content_.substr(0, 123'456);
    auto path = tunvord::cli::pull(entry_, options(hub));
    ASSERT_TRUE(path) << path.error().message;
    EXPECT_EQ(read(*path), content_);
}

TEST_F(Pull, StartsAgainWhenTheServerIgnoresTheRange) {
    FakeHub hub(content_);
    hub.ignore_range();
    fs::create_directories(dir_);
    std::ofstream(dir_ / "test-model.gguf.part", std::ios::binary) << content_.substr(0, 1000);
    auto path = tunvord::cli::pull(entry_, options(hub));
    ASSERT_TRUE(path) << path.error().message;
    EXPECT_EQ(read(*path), content_);
}

TEST_F(Pull, AWrongHashIsRefusedAndDeleted) {
    FakeHub hub(content_ + "x");  // the server's file differs from the pin
    entry_.size = content_.size() + 1;
    auto path = tunvord::cli::pull(entry_, options(hub));
    ASSERT_FALSE(path);
    EXPECT_NE(path.error().message.find("not the pinned"), std::string::npos) << path.error().message;
    EXPECT_FALSE(fs::exists(dir_ / "test-model.gguf"));
    EXPECT_FALSE(fs::exists(dir_ / "test-model.gguf.part"));
}

TEST_F(Pull, ADamagedFileUnderItsFinalNameIsReported) {
    FakeHub hub(content_);
    fs::create_directories(dir_);
    std::string damaged = content_;
    damaged[1000] = 'X';
    std::ofstream(dir_ / "test-model.gguf", std::ios::binary) << damaged;
    auto path = tunvord::cli::pull(entry_, options(hub));
    ASSERT_FALSE(path);
    EXPECT_NE(path.error().message.find("doesn't match its pin"), std::string::npos);
}

// Loading checks a pinned model's size and sample digest. A file can be checked by size alone when
// its pin has no sample digest, and damage at the start or end is found either way it is pinned.
TEST_F(Pull, TheQuickCheckFindsAWrongSizeAndADamagedEnd) {
    fs::create_directories(dir_);
    const fs::path file = dir_ / "model.gguf";
    std::string content(5U << 20U, 'w');
    std::ofstream(file, std::ios::binary) << content;
    const std::string sample = *tunvord::server::sample_sha256_file(file);
    const std::string sha = sha_of(content);
    CatalogEntry entry{"test-model", "org/repo", "rev", "model.gguf", content.size(), sha, "MIT", sample};
    EXPECT_EQ(tunvord::cli::quick_check(file, entry), std::nullopt);

    content.front() = 'X';  // the damage this disk does most: the start of a file
    std::ofstream(file, std::ios::binary | std::ios::trunc) << content;
    const std::string damaged = tunvord::cli::quick_check(file, entry).value_or("");
    EXPECT_NE(damaged.find("damaged"), std::string::npos) << damaged;
    EXPECT_NE(damaged.find("tunvord pull test-model"), std::string::npos) << damaged;

    entry.sample_sha256 = {};  // size only
    EXPECT_EQ(tunvord::cli::quick_check(file, entry), std::nullopt);
    entry.size += 1;
    const std::string wrong = tunvord::cli::quick_check(file, entry).value_or("");
    EXPECT_NE(wrong.find("pin says"), std::string::npos) << wrong;
}

TEST(Catalog, NamesAreUniqueAndPinsWellFormed) {
    std::set<std::string_view> names;
    for (const auto& m : tunvord::cli::catalog()) {
        EXPECT_TRUE(names.insert(m.name).second) << m.name;
        EXPECT_EQ(m.sha256.size(), 64U) << m.name;
        EXPECT_EQ(m.revision.size(), 40U) << m.name;
        EXPECT_TRUE(m.sample_sha256.empty() || m.sample_sha256.size() == 64U) << m.name;
        EXPECT_EQ(tunvord::cli::find_model(m.name), &m);
    }
    EXPECT_EQ(tunvord::cli::find_model("nope"), nullptr);
}

}  // namespace
