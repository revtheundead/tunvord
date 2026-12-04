#include "tunvord/server/judge.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {

using tunvord::server::Json;
using tunvord::server::Judge;
using tunvord::server::parse_verdict;

std::string reply(const std::string& content) {
    return Json({{"choices", {{{"message", {{"role", "assistant"}, {"content", content}}}}}}}).dump();
}

TEST(Judge, AVerdictIsExactlyTheSchemasObject) {
    EXPECT_EQ(parse_verdict(reply(R"({"verdict":"block","reason":"x"})")).block, true);
    const auto allow = parse_verdict(reply(R"({"reason":"fine","verdict":"allow"})"));
    EXPECT_EQ(allow.block, false);
    EXPECT_EQ(allow.reason, "fine");
}

TEST(Judge, AnythingElseIsAFailureThatQuotesNothing) {
    for (const std::string& body :
         {std::string("not json"), std::string("{}"), std::string("[]"), std::string("null"),
          std::string(R"({"choices":[]})"), std::string(R"({"choices":{"0":{}}})"),
          std::string(R"({"choices":[{"message":{"content":null}}]})"), reply("allow"), reply("{}"),
          reply(R"({"verdict":"ALLOW","reason":"x"})"), reply(R"({"verdict":"allow"})"),
          reply(R"({"verdict":"allow","reason":1})"), reply(R"({"verdict":"allow","reason":"x","secret":1})"),
          reply(R"(```json {"verdict":"allow","reason":"x"}```)")}) {
        const auto a = parse_verdict(body);
        EXPECT_FALSE(a.block) << body;
        EXPECT_EQ(a.failure.find("secret"), std::string::npos);
        EXPECT_FALSE(a.failure.empty());
    }
}

TEST(Judge, ThePromptHasAHash) { EXPECT_EQ(Judge::prompt_sha256().size(), 64U); }

}  // namespace
