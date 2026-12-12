#include "tunvord/server/sha256.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

using tunvord::server::Sha256;

std::string digest(const std::string& message) {
    Sha256 h;
    h.update(message.data(), message.size());
    return h.hex();
}

// The SHA-256 examples from NIST's FIPS 180-2 and its test vectors.
TEST(Sha256, NistKnownAnswers) {
    EXPECT_EQ(digest(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(digest("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(digest("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    EXPECT_EQ(digest(std::string(1'000'000, 'a')),
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST(Sha256, PiecesGiveTheSameDigestAsTheWhole) {
    const std::string message(100'003, 'x');
    Sha256 h;
    for (std::size_t i = 0; i < message.size(); i += 4097) {
        const std::size_t n = std::min<std::size_t>(4097, message.size() - i);
        h.update(message.data() + i, n);
    }
    EXPECT_EQ(h.hex(), digest(message));
}

TEST(Sha256, FilesHashLikeTheirBytes) {
    const auto path = std::filesystem::temp_directory_path() / "tunvord-sha256-test.bin";
    const std::string content(9 * 1024 * 1024 + 7, 'q');  // more than two read blocks
    std::ofstream(path, std::ios::binary) << content;
    std::uint64_t last = 0;
    const auto got = tunvord::server::sha256_file(path, [&](std::uint64_t done) { last = done; });
    std::filesystem::remove(path);
    ASSERT_TRUE(got);
    EXPECT_EQ(*got, digest(content));
    EXPECT_EQ(last, content.size());
    EXPECT_FALSE(tunvord::server::sha256_file(path));  // gone now
}

// The sample digest's known answer, the same as python/tests/test_scan_models.py's: bytes i % 251
// over 5 MiB and 123 bytes, more than the whole-file limit, so the digest samples it.
TEST(Sha256, TheSampleDigestMatchesTheScannersKnownAnswer) {
    const auto path = std::filesystem::temp_directory_path() / "tunvord-sample-test.bin";
    std::string content(5 * 1024 * 1024 + 123, '\0');
    for (std::size_t i = 0; i < content.size(); ++i) {
        content[i] = static_cast<char>(i % 251);
    }
    std::ofstream(path, std::ios::binary) << content;
    const auto got = tunvord::server::sample_sha256_file(path);
    ASSERT_TRUE(got);
    EXPECT_EQ(*got, "d2be7e97f0272b97eaa2d6b97bd740fd52d6eba2074c0f890811789b883076b1");
    // The last byte is in the last chunk; a byte between two chunks isn't sampled.
    content.back() = static_cast<char>(content.back() ^ 0x55);
    std::ofstream(path, std::ios::binary | std::ios::trunc) << content;
    EXPECT_NE(*tunvord::server::sample_sha256_file(path), *got);
    std::filesystem::remove(path);
    EXPECT_FALSE(tunvord::server::sample_sha256_file(path));
}

TEST(Sha256, ASmallFileIsSampledWhole) {
    const auto path = std::filesystem::temp_directory_path() / "tunvord-sample-small.bin";
    const std::string content(1000, 'z');
    std::ofstream(path, std::ios::binary) << content;
    const auto got = tunvord::server::sample_sha256_file(path);
    std::filesystem::remove(path);
    ASSERT_TRUE(got);
    std::string expected("\xe8\x03\0\0\0\0\0\0", 8);  // 1000 as 8 little-endian bytes
    EXPECT_EQ(*got, digest(expected + content));
}

}  // namespace
