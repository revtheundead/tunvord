#include "tunvord/tokenizer/tokenizer.hpp"

#include <gtest/gtest.h>

TEST(TokenizerSmoke, LibraryBuildsAndLinks) { EXPECT_EQ(tunvord::tokenizer::library_name(), "tokenizer"); }
