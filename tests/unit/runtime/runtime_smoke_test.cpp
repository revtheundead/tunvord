#include "tunvord/runtime/runtime.hpp"

#include <gtest/gtest.h>

TEST(RuntimeSmoke, LibraryBuildsAndLinks) { EXPECT_EQ(tunvord::runtime::library_name(), "runtime"); }
