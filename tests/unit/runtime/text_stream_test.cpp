#include "tunvord/runtime/text_stream.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {

using tunvord::runtime::incomplete_utf8_tail;
using tunvord::runtime::TextStream;

// Pushes each piece and returns everything sent, finish() included.
std::string run(TextStream& s, const std::vector<std::string>& pieces) {
    std::string out;
    for (const auto& p : pieces) {
        out += s.push(p);
    }
    return out + s.finish();
}

TEST(TextStream, SendsTextAtOnceWithoutStopStrings) {
    TextStream s;
    EXPECT_EQ(s.push("Hello"), "Hello");
    EXPECT_EQ(s.push(", world"), ", world");
    EXPECT_EQ(s.finish(), "");
}

TEST(TextStream, HoldsACharacterSplitAcrossTokens) {
    TextStream s;
    const std::string euro = "\xE2\x82\xAC";  // U+20AC in three bytes
    EXPECT_EQ(s.push("a" + euro.substr(0, 1)), "a");
    EXPECT_EQ(s.push(euro.substr(1, 1)), "");
    EXPECT_EQ(s.push(euro.substr(2)), euro);
}

TEST(TextStream, NeverSendsAStopStringOrWhatFollows) {
    TextStream s({"END"});
    EXPECT_EQ(run(s, {"one E", "N", "D two"}), "one ");
    EXPECT_TRUE(s.stopped());
    EXPECT_EQ(s.push("more"), "");
}

TEST(TextStream, ReleasesHeldTextWhenTheStopStringDoesNotComplete) {
    TextStream s({"END"});
    EXPECT_EQ(s.push("one EN"), "one ");
    EXPECT_EQ(s.push("X"), "ENX");
    EXPECT_FALSE(s.stopped());
    EXPECT_EQ(s.push("E"), "");
    EXPECT_EQ(s.finish(), "E");  // the reply ended first, so the held text goes out
}

TEST(TextStream, TheEarliestOfSeveralStopStringsWins) {
    TextStream s({"cd", "b"});
    EXPECT_EQ(run(s, {"abcd"}), "a");
}

TEST(TextStream, AStopStringInsideOneTokenCutsIt) {
    TextStream s({"\n\n"});
    EXPECT_EQ(run(s, {"line\n\nnext"}), "line");
}

TEST(TextStream, IncompleteTailCountsOnlyUnfinishedCharacters) {
    EXPECT_EQ(incomplete_utf8_tail("abc"), 0U);
    EXPECT_EQ(incomplete_utf8_tail("a\xC3"), 1U);
    EXPECT_EQ(incomplete_utf8_tail("a\xC3\xA9"), 0U);
    EXPECT_EQ(incomplete_utf8_tail("\xF0\x9F\x98"), 3U);
    EXPECT_EQ(incomplete_utf8_tail("\xF0\x9F\x98\x80"), 0U);
    EXPECT_EQ(incomplete_utf8_tail("\x80\x80"), 0U);  // stray continuation bytes never complete
}

}  // namespace
