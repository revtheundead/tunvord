#include "tunvord/chat/chat.hpp"

#include <gtest/gtest.h>

TEST(ChatSmoke, LibraryBuildsAndLinks) { EXPECT_EQ(tunvord::chat::library_name(), "chat"); }
