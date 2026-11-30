#include "tunvord/kernels/kernels.hpp"

#include <gtest/gtest.h>

TEST(KernelsSmoke, LibraryBuildsAndLinks) { EXPECT_EQ(tunvord::kernels::library_name(), "kernels"); }
