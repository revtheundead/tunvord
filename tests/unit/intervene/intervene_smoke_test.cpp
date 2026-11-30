#include "tunvord/intervene/intervene.hpp"

#include <gtest/gtest.h>

TEST(InterveneSmoke, LibraryBuildsAndLinks) { EXPECT_EQ(tunvord::intervene::library_name(), "intervene"); }
