#include "tunvord/observe/observe.hpp"

#include <gtest/gtest.h>

TEST(ObserveSmoke, LibraryBuildsAndLinks) { EXPECT_EQ(tunvord::observe::library_name(), "observe"); }
