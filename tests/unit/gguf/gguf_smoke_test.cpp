#include "tunvord/gguf/gguf.hpp"

#include <gtest/gtest.h>

TEST(GgufSmoke, LibraryBuildsAndLinks) { EXPECT_EQ(tunvord::gguf::library_name(), "gguf"); }
