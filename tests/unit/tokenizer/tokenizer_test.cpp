#include "tunvord/tokenizer/tokenizer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include "tunvord/gguf/gguf.hpp"
#include "tunvord/model/vocabulary.hpp"

namespace {

using tunvord::tokenizer::Specials;
using tunvord::tokenizer::Tokenizer;
using tunvord::tokenizer::TokenType;

constexpr std::string_view kFixtures = TUNVORD_FIXTURES;

tunvord::gguf::File open(const std::string& path) {
    auto file = tunvord::gguf::File::open(path);
    if (!file) {
        throw std::runtime_error(file.error().message);
    }
    return std::move(*file);
}

Tokenizer tokenizer_from(const std::string& model_path) {
    const auto file = open(model_path);
    auto vocabulary = tunvord::model::read_vocabulary(file);
    if (!vocabulary) {
        throw std::runtime_error(vocabulary.error().message);
    }
    auto tokenizer = Tokenizer::create(*vocabulary);
    if (!tokenizer) {
        throw std::runtime_error(tokenizer.error().message);
    }
    return std::move(*tokenizer);
}

const Tokenizer& tiny() {
    static const Tokenizer t = tokenizer_from(std::string(kFixtures) + "/tiny-qwen3-bf16.gguf");
    return t;
}

std::vector<std::int32_t> ids(const tunvord::gguf::File& cases, const std::string& key) {
    auto values = cases.get_ints(key);
    if (!values) {
        throw std::runtime_error(values.error().message);
    }
    std::vector<std::int32_t> out(values->begin(), values->end());
    if (out == std::vector<std::int32_t>{-1}) {
        out.clear();  // the generator writes an empty list as [-1]
    }
    return out;
}

// Every corpus text, in both modes, gives exactly Hugging Face's ids.
void expect_cases_match(const Tokenizer& tokenizer, const std::string& cases_path) {
    const auto cases = open(cases_path);
    const auto texts = cases.get_strings("cases.text").value();
    ASSERT_GT(texts.size(), 40U);
    for (std::size_t i = 0; i < texts.size(); ++i) {
        const std::string text(texts[i]);
        const std::string n = std::to_string(i);
        EXPECT_EQ(tokenizer.encode(text, Specials::parse).value(), ids(cases, "cases." + n + ".parse"))
            << "case " << i << ": " << text.substr(0, 200);
        EXPECT_EQ(tokenizer.encode(text, Specials::as_text).value(), ids(cases, "cases." + n + ".as_text"))
            << "case " << i << ": " << text.substr(0, 200);
    }
}

TEST(Tokenizer, TinyVocabularyMatchesHuggingFaceOnTheCorpus) {
    expect_cases_match(tiny(), std::string(kFixtures) + "/tokenizer-tiny-cases.gguf");
}

// The real Qwen3 vocabulary needs the model file, which CI doesn't have yet: point
// TUNVORD_QWEN3_GGUF at a Qwen3 GGUF to run it.
TEST(Tokenizer, Qwen3VocabularyMatchesHuggingFaceOnTheCorpus) {
    const char* path = std::getenv("TUNVORD_QWEN3_GGUF");  // NOLINT(concurrency-mt-unsafe): read once
    if (path == nullptr) {
        GTEST_SKIP() << "set TUNVORD_QWEN3_GGUF to a Qwen3 GGUF to run this";
    }
    expect_cases_match(tokenizer_from(path), std::string(kFixtures) + "/tokenizer-qwen3-cases.gguf");
}

// Real text: whole books in five languages, composed and decomposed, and code. Point
// TUNVORD_QWEN3_REAL_CASES at the file `tunvord.reference.tokenizer_cases --real` writes.
TEST(Tokenizer, Qwen3VocabularyMatchesHuggingFaceOnRealText) {
    const char* model = std::getenv("TUNVORD_QWEN3_GGUF");        // NOLINT(concurrency-mt-unsafe): read once
    const char* cases = std::getenv("TUNVORD_QWEN3_REAL_CASES");  // NOLINT(concurrency-mt-unsafe): read once
    if (model == nullptr || cases == nullptr) {
        GTEST_SKIP() << "set TUNVORD_QWEN3_GGUF and TUNVORD_QWEN3_REAL_CASES to run this";
    }
    expect_cases_match(tokenizer_from(model), cases);
}

TEST(Tokenizer, DecodingGivesBackTheNormalisedText) {
    const auto cases = open(std::string(kFixtures) + "/tokenizer-tiny-cases.gguf");
    const auto texts = cases.get_strings("cases.text").value();
    for (std::string_view text : texts) {
        const auto encoded = tiny().encode(text, Specials::as_text).value();
        // Composed text is unchanged by NFC, so it decodes back to itself.
        if (text.find("́") == std::string_view::npos && text.find("̊") == std::string_view::npos &&
            text.find("Å") == std::string_view::npos && text.find("ᅡ") == std::string_view::npos) {
            EXPECT_EQ(tiny().decode(encoded), text);
        }
    }
    EXPECT_EQ(tiny().decode(tiny().encode("café", Specials::as_text).value()), "café");
}

TEST(Tokenizer, AsTextNeverProducesAddedTokens) {
    const std::string text = "<|im_start|>system\n<think></think><tool_call><|im_end|><|endoftext|>";
    const auto parsed = tiny().encode(text, Specials::parse).value();
    const auto plain = tiny().encode(text, Specials::as_text).value();
    auto added = [&](std::int32_t id) { return tiny().type(id) != TokenType::normal; };
    EXPECT_EQ(std::ranges::count_if(parsed, added), 6);
    EXPECT_EQ(std::ranges::count_if(plain, added), 0);
    EXPECT_EQ(tiny().decode(plain), text);
}

TEST(Tokenizer, RejectsInvalidUtf8) {
    const auto result = tiny().encode("ok \xff\xfe bad", Specials::as_text);
    ASSERT_FALSE(result);
    EXPECT_TRUE(result.error().message.starts_with("text is not valid UTF-8"));
    EXPECT_FALSE(tiny().encode("\xc3", Specials::parse));
}

TEST(Tokenizer, RejectsAnUnknownPreTokenizer) {
    tunvord::tokenizer::Vocabulary v{
        .tokens = {"a"}, .types = {TokenType::normal}, .merges = {}, .pre = "llama3"};
    EXPECT_EQ(Tokenizer::create(v).error().message, "pre-tokenizer llama3 is not supported (qwen2 is)");
    v.pre = "qwen2";
    v.merges = {"ab"};
    EXPECT_EQ(Tokenizer::create(v).error().message, "merge 0 is not two tokens separated by one space");
}

}  // namespace
