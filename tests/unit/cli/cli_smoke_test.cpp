#include "tunvord/cli/cli.hpp"

#include <gtest/gtest.h>

TEST(CliSmoke, LibraryBuildsAndLinks) { EXPECT_EQ(tunvord::cli::library_name(), "cli"); }
