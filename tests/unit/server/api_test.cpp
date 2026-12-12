#include "tunvord/server/api.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {

using tunvord::server::Json;
using tunvord::server::parse_chat;
using tunvord::server::parse_completion;
using tunvord::server::text_at;

Json chat_body(Json extra = Json::object()) {
    Json body = {{"model", "m"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}};
    for (const auto& [k, v] : extra.items()) {
        body[k] = v;
    }
    return body;
}

// The param a 400 names, or "" if the request parsed.
std::string rejected(const Json& extra) {
    auto r = parse_chat(chat_body(extra), false);
    return r ? std::string() : r.error().param;
}

TEST(ChatRequest, ReadsTheSupportedFields) {
    auto r = parse_chat(chat_body({{"stream", true},
                                   {"stream_options", {{"include_usage", true}}},
                                   {"max_completion_tokens", 50},
                                   {"temperature", 0.5},
                                   {"top_p", 0.9},
                                   {"top_k", 20},
                                   {"min_p", 0.05},
                                   {"seed", -1},
                                   {"stop", "###"},
                                   {"logprobs", true},
                                   {"top_logprobs", 3},
                                   {"logit_bias", {{"42", -100}}},
                                   {"n", 1}}),
                        false);
    ASSERT_TRUE(r) << r.error().message;
    EXPECT_TRUE(r->common.stream);
    EXPECT_TRUE(r->common.include_usage);
    EXPECT_EQ(r->common.max_tokens, 50U);
    EXPECT_FLOAT_EQ(r->common.sampling.temperature, 0.5F);
    EXPECT_EQ(r->common.sampling.top_k, 20);
    EXPECT_EQ(r->common.sampling.seed, ~std::uint64_t{0});
    EXPECT_EQ(r->common.stop, std::vector<std::string>{"###"});
    EXPECT_EQ(r->common.top_logprobs, 3U);
    ASSERT_EQ(r->common.sampling.logit_bias.size(), 1U);
    EXPECT_EQ(r->common.sampling.logit_bias[0].first, 42);
    EXPECT_TRUE(r->common.ignored.empty());
}

TEST(ChatRequest, UnsupportedFieldsThatChangeTheOutputAreRejectedByName) {
    EXPECT_EQ(rejected({{"tools", Json::array()}}), "tools");
    EXPECT_EQ(rejected({{"response_format", {{"type", "json_object"}}}}), "response_format");
    EXPECT_EQ(rejected({{"n", 2}}), "n");
    EXPECT_EQ(rejected({{"modalities", {"text", "audio"}}}), "modalities");
    EXPECT_EQ(rejected({{"chat_template_kwargs", {{"tools_in_system", true}}}}),
              "chat_template_kwargs.tools_in_system");
    EXPECT_EQ(rejected({{"chat_template_kwargs", {{"enable_thinking", "yes"}}}}),
              "chat_template_kwargs.enable_thinking");
}

TEST(ChatRequest, HarmlessAndUnknownFieldsAreListed) {
    auto r = parse_chat(
        chat_body({{"user", "u1"}, {"metadata", {{"a", "b"}}}, {"mystery", 1}, {"store", nullptr}}), false);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->common.ignored,
              (std::vector<std::string>{"user", "metadata", "mystery"}));  // null counts as absent
}

TEST(ChatRequest, BadValuesNameTheirField) {
    EXPECT_EQ(rejected({{"temperature", "hot"}}), "temperature");
    EXPECT_EQ(rejected({{"max_tokens", 0}}), "max_tokens");
    EXPECT_EQ(rejected({{"max_tokens", 5}, {"max_completion_tokens", 6}}), "max_tokens");
    EXPECT_EQ(rejected({{"top_logprobs", 2}}), "top_logprobs");  // without logprobs
    EXPECT_EQ(rejected({{"top_logprobs", 21}, {"logprobs", true}}), "top_logprobs");
    EXPECT_EQ(rejected({{"stop", {1, 2}}}), "stop");
    EXPECT_EQ(rejected({{"logit_bias", {{"x", 1}}}}), "logit_bias");
    EXPECT_EQ(rejected({{"stream_options", {{"include_usage", true}}}}), "stream_options");  // not streaming
    EXPECT_EQ(rejected({{"reasoning_effort", "extreme"}}), "reasoning_effort");
    EXPECT_FALSE(parse_chat(chat_body({{"temperature", 3}}), false));  // outside 0 to 2
}

TEST(ChatRequest, ProgressIsAnOptInFlag) {
    auto asked = parse_chat(chat_body({{"stream", true}, {"tunvord", {{"progress", true}}}}), false);
    ASSERT_TRUE(asked);
    EXPECT_TRUE(asked->common.progress);
    auto plain = parse_chat(chat_body({{"stream", true}}), false);
    ASSERT_TRUE(plain);
    EXPECT_FALSE(plain->common.progress);
    EXPECT_EQ(rejected({{"tunvord", {{"progress", "yes"}}}}), "tunvord.progress");
    EXPECT_EQ(rejected({{"tunvord", {{"progres", true}}}}), "tunvord.progres");
}

TEST(ChatRequest, MessagesAreCheckedAndNormalised) {
    EXPECT_EQ(rejected({{"messages", Json::array()}}), "messages");
    EXPECT_EQ(rejected({{"messages", {{{"role", "wizard"}, {"content", "x"}}}}}), "messages[0].role");
    EXPECT_EQ(rejected({{"messages", {{{"role", "user"}}}}}), "messages[0].content");
    EXPECT_EQ(rejected({{"messages", {{{"role", "user"}, {"content", {{{"type", "image_url"}}}}}}}}),
              "messages[0].content[0]");
    // A field of the wrong type is a 400, not a throw (found by the request fuzzer).
    EXPECT_EQ(rejected({{"messages", {{{"role", "user"}, {"content", {{{"type", Json::array()}}}}}}}}),
              "messages[0].content[0]");
    EXPECT_EQ(rejected({{"messages", {{{"role", "user"}, {"content", {{{"type", 1}, {"text", "a"}}}}}}}}),
              "messages[0].content[0]");
    EXPECT_EQ(text_at(Json::array(), "type"), "");
    EXPECT_EQ(text_at({{"type", 1}}, "type"), "");
    EXPECT_EQ(text_at({{"type", "text"}}, "type"), "text");

    auto r = parse_chat(
        chat_body({{"messages",
                    {{{"role", "developer"}, {"content", "be brief"}},
                     {{"role", "user"},
                      {"content", {{{"type", "text"}, {"text", "a"}}, {{"type", "text"}, {"text", "b"}}}}},
                     {{"role", "assistant"}, {"content", nullptr}, {"reasoning", "hm"}}}}}),
        false);
    ASSERT_TRUE(r) << r.error().message;
    EXPECT_EQ(r->messages[0]["role"], "system");
    EXPECT_EQ(r->messages[1]["content"], "a\nb");
    EXPECT_EQ(r->messages[2]["content"], "");
    EXPECT_EQ(r->messages[2]["reasoning_content"], "hm");
}

TEST(ChatRequest, ThinkingFollowsKwargThenEffortThenDefault) {
    auto thinking = [](const Json& extra, bool def) {
        return parse_chat(chat_body(extra), def)->enable_thinking;
    };
    EXPECT_FALSE(thinking({}, false));
    EXPECT_TRUE(thinking({}, true));
    EXPECT_TRUE(thinking({{"reasoning_effort", "low"}}, false));
    EXPECT_FALSE(thinking({{"reasoning_effort", "none"}}, true));
    EXPECT_FALSE(thinking(
        {{"reasoning_effort", "high"}, {"chat_template_kwargs", {{"enable_thinking", false}}}}, true));
    auto r = parse_chat(chat_body({{"thinking_token_budget", 64}}), true);
    EXPECT_EQ(r->thinking_budget, 64U);
    EXPECT_EQ(rejected({{"thinking_token_budget", 64}, {"reasoning_budget_tokens", 32}}),
              "thinking_token_budget");
}

TEST(CompletionRequest, PromptForms) {
    auto text = parse_completion({{"prompt", "once upon"}});
    ASSERT_TRUE(text);
    EXPECT_EQ(text->prompt_text, "once upon");
    EXPECT_EQ(text->common.max_tokens, 16U);  // OpenAI's default for completions
    auto ids = parse_completion({{"prompt", {{1, 2, 3}}}});
    ASSERT_TRUE(ids);
    EXPECT_EQ(ids->prompt_ids, (std::vector<std::int32_t>{1, 2, 3}));
    EXPECT_FALSE(parse_completion({{"prompt", {"a", "b"}}}));  // two prompts would be n = 2
    EXPECT_EQ(parse_completion({{"prompt", "x"}, {"echo", true}}).error().param, "echo");
    EXPECT_EQ(parse_completion({{"prompt", "x"}, {"best_of", 2}}).error().param, "best_of");
    auto lp = parse_completion({{"prompt", "x"}, {"logprobs", 2}});
    EXPECT_TRUE(lp->common.logprobs);
    EXPECT_EQ(lp->common.top_logprobs, 2U);
}

TEST(Errors, HaveOpenAisShape) {
    const Json j = tunvord::server::to_json({400, "bad", "temperature", "invalid_request_error", {}});
    EXPECT_EQ(j["error"]["message"], "bad");
    EXPECT_EQ(j["error"]["param"], "temperature");
    EXPECT_TRUE(j["error"]["code"].is_null());
}

TEST(Dump, ReplacesInvalidUtf8) { EXPECT_EQ(tunvord::server::dump(Json("a\xE2\x82")), "\"a\xEF\xBF\xBD\""); }

}  // namespace
