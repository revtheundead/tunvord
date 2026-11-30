#include "tunvord/model/model.hpp"

#include <gtest/gtest.h>

TEST(ModelSmoke, LibraryBuildsAndLinks) { EXPECT_EQ(tunvord::model::library_name(), "model"); }
