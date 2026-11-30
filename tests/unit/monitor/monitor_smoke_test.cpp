#include "tunvord/monitor/monitor.hpp"

#include <gtest/gtest.h>

TEST(MonitorSmoke, LibraryBuildsAndLinks) { EXPECT_EQ(tunvord::monitor::library_name(), "monitor"); }
