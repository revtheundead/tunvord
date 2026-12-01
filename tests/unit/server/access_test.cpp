#include "tunvord/server/access.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {

using tunvord::server::bearer_matches;
using tunvord::server::host_allowed;
using tunvord::server::is_loopback;

const std::vector<std::string> kNone;

TEST(HostCheck, AcceptsLocalhostNamesAndIpLiterals) {
    EXPECT_TRUE(host_allowed("localhost", kNone));
    EXPECT_TRUE(host_allowed("localhost:8080", kNone));
    EXPECT_TRUE(host_allowed("LocalHost.:8080", kNone));
    EXPECT_TRUE(host_allowed("app.localhost:8080", kNone));
    EXPECT_TRUE(host_allowed("192.168.1.20:8080", kNone));  // a phone on the LAN
    EXPECT_TRUE(host_allowed("127.0.0.1:18080", kNone));    // a container's mapped port
    EXPECT_TRUE(host_allowed("10.1.2.3:8080", kNone));      // a Kubernetes probe on the pod IP
    EXPECT_TRUE(host_allowed("[::1]:8080", kNone));
    EXPECT_TRUE(host_allowed("[fe80::1]", kNone));
}

TEST(HostCheck, RejectsOtherNamesUnlessListed) {
    EXPECT_FALSE(host_allowed("evil.example", kNone));  // a DNS rebinding name
    EXPECT_FALSE(host_allowed("evil.example:8080", kNone));
    EXPECT_FALSE(host_allowed("localhost.evil.example", kNone));
    EXPECT_FALSE(host_allowed("", kNone));
    EXPECT_FALSE(host_allowed("::1", kNone));  // IPv6 needs brackets in Host
    EXPECT_FALSE(host_allowed("[::1", kNone));
    EXPECT_FALSE(host_allowed("[not-an-ip]", kNone));
    EXPECT_FALSE(host_allowed("1.2.3", kNone));
    const std::vector<std::string> allowed = {"tunvord.internal"};
    EXPECT_TRUE(host_allowed("TUNVORD.internal:443", allowed));
    EXPECT_FALSE(host_allowed("other.internal", allowed));
}

TEST(Access, LoopbackAddresses) {
    EXPECT_TRUE(is_loopback("127.0.0.1"));
    EXPECT_TRUE(is_loopback("127.1.2.3"));
    EXPECT_TRUE(is_loopback("localhost"));
    EXPECT_TRUE(is_loopback("::1"));
    EXPECT_FALSE(is_loopback("0.0.0.0"));
    EXPECT_FALSE(is_loopback("192.168.1.2"));
    EXPECT_FALSE(is_loopback("::"));
}

TEST(Access, BearerKey) {
    EXPECT_TRUE(bearer_matches("Bearer secret", "secret"));
    EXPECT_TRUE(bearer_matches("bearer secret", "secret"));
    EXPECT_FALSE(bearer_matches("Bearer secreT", "secret"));
    EXPECT_FALSE(bearer_matches("Bearer secret2", "secret"));
    EXPECT_FALSE(bearer_matches("Bearer ", "secret"));
    EXPECT_FALSE(bearer_matches("Basic secret", "secret"));
    EXPECT_FALSE(bearer_matches("", "secret"));
}

}  // namespace
