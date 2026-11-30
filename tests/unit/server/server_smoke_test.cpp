#include "tunvord/server/server.hpp"

#include <gtest/gtest.h>

TEST(ServerSmoke, LibraryBuildsAndLinks) { EXPECT_EQ(tunvord::server::library_name(), "server"); }
