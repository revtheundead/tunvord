#include "tunvord/gguf/gguf.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

using tunvord::gguf::File;
using tunvord::gguf::TensorType;
using tunvord::gguf::ValueType;

constexpr std::string_view kFixtures = TUNVORD_FIXTURES;

std::string fixture(std::string_view name) { return std::string(kFixtures) + "/" + std::string(name); }

// Builds GGUF bytes by hand, so each test can break exactly one thing.
class Builder {
  public:
    template <typename T>
    Builder& put(T value) {
        const auto* p = reinterpret_cast<const std::byte*>(&value);
        bytes_.insert(bytes_.end(), p, p + sizeof(T));
        return *this;
    }
    Builder& str(std::string_view s) {
        put<std::uint64_t>(s.size());
        const auto* p = reinterpret_cast<const std::byte*>(s.data());
        bytes_.insert(bytes_.end(), p, p + s.size());
        return *this;
    }
    Builder& header(std::uint64_t n_tensors, std::uint64_t n_metadata, std::uint32_t version = 3) {
        return put<std::uint32_t>(0x46554747U).put(version).put(n_tensors).put(n_metadata);
    }
    Builder& pad_to(std::size_t alignment) {
        while (bytes_.size() % alignment != 0) {
            bytes_.push_back(std::byte{0});
        }
        return *this;
    }
    Builder& zeros(std::size_t n) {
        bytes_.insert(bytes_.end(), n, std::byte{0});
        return *this;
    }
    [[nodiscard]] std::span<const std::byte> bytes() const { return bytes_; }

  private:
    std::vector<std::byte> bytes_;
};

// One F32 tensor "t" of 8 values at data offset `offset`, with optional extra type id.
Builder one_tensor(std::uint64_t offset = 0, std::uint32_t type = 0, std::uint64_t row = 8) {
    Builder b;
    b.header(1, 1).str("general.architecture").put<std::uint32_t>(8).str("test");
    b.str("t").put<std::uint32_t>(1).put<std::uint64_t>(row).put(type).put(offset);
    b.pad_to(32).zeros(64);
    return b;
}

TEST(Gguf, ReadsTheTinyModel) {
    auto file = File::open(fixture("tiny-qwen3-bf16.gguf"));
    ASSERT_TRUE(file) << file.error().message;
    EXPECT_EQ(file->version(), 3U);
    EXPECT_EQ(file->get_string("general.architecture").value(), "qwen3");
    EXPECT_EQ(file->get_uint("qwen3.block_count").value(), 2U);
    EXPECT_EQ(file->get_uint("qwen3.attention.key_length").value(), 32U);
    EXPECT_DOUBLE_EQ(file->get_float("qwen3.rope.freq_base").value(), 1e6);
    EXPECT_EQ(file->tensors().size(), 24U);

    const auto* embd = file->tensor("token_embd.weight");
    ASSERT_NE(embd, nullptr);
    EXPECT_EQ(embd->type, TensorType::bf16);
    EXPECT_EQ(embd->shape, (std::vector<std::uint64_t>{64, 320}));
    EXPECT_EQ(embd->rows(), 320U);
    EXPECT_EQ(embd->row_bytes(), 128U);
    EXPECT_EQ(embd->data.size(), 320U * 128U);

    auto tokens = file->get_strings("tokenizer.ggml.tokens");
    ASSERT_TRUE(tokens);
    EXPECT_EQ(tokens->size(), 320U);
    EXPECT_EQ(tokens->back(), "</think>");
    EXPECT_EQ(file->get_ints("tokenizer.ggml.token_type").value().size(), 320U);
    EXPECT_TRUE(file->get_string("tokenizer.chat_template").value().starts_with("{%- for message"));
}

TEST(Gguf, ReadsEveryV1TypeInTheKernelFixture) {
    auto file = File::open(fixture("kernel-blocks.gguf"));
    ASSERT_TRUE(file) << file.error().message;
    for (auto type : {TensorType::f32, TensorType::f16, TensorType::bf16, TensorType::q8_0, TensorType::q4_0,
                      TensorType::q4_k, TensorType::q5_k, TensorType::q6_k}) {
        const std::string name = std::string(tunvord::gguf::type_name(type)) + ".raw";
        const auto* t = file->tensor(name);
        ASSERT_NE(t, nullptr) << name;
        EXPECT_EQ(t->type, type);
        EXPECT_EQ(t->row_length(), 512U);
        EXPECT_EQ(t->rows(), 4U);
        EXPECT_EQ(t->data.size(), 4 * t->row_bytes());
    }
}

TEST(Gguf, TypedReadsNameTheKeyThatIsWrong) {
    auto file = File::open(fixture("tiny-qwen3-bf16.gguf"));
    ASSERT_TRUE(file);
    EXPECT_EQ(file->get_uint("missing.key").error().message, "missing key missing.key");
    EXPECT_FALSE(file->get_uint("general.architecture"));
    EXPECT_FALSE(file->get_string("qwen3.block_count"));
    EXPECT_FALSE(file->get_strings("general.architecture"));
}

TEST(Gguf, AMinimalHandBuiltFileReads) {
    Builder b = one_tensor();
    auto file = File::parse(b.bytes());
    ASSERT_TRUE(file) << file.error().message;
    EXPECT_EQ(file->tensor("t")->data.size(), 32U);
}

TEST(Gguf, EveryTruncationIsAnErrorNotACrash) {
    // Every prefix of the header and tensor table, and a spread of prefixes into the data.
    auto full = File::open(fixture("tiny-qwen3-q8_0.gguf"));
    ASSERT_TRUE(full);
    const auto first = full->tensors().front().data.data();
    auto mapped = tunvord::gguf::MappedFile::open(fixture("tiny-qwen3-q8_0.gguf"));
    ASSERT_TRUE(mapped);
    const auto bytes = mapped->bytes();
    const auto header_size = static_cast<std::size_t>(first - bytes.data());
    for (std::size_t n = 0; n < bytes.size(); n += (n < header_size ? 1 : 997)) {
        EXPECT_FALSE(File::parse(bytes.first(n))) << "prefix of " << n << " bytes";
    }
}

TEST(Gguf, RejectsBadFiles) {
    auto parse_error = [](const Builder& b) {
        auto file = File::parse(b.bytes());
        return file ? std::string("parsed") : file.error().message;
    };
    EXPECT_EQ(parse_error(Builder().put<std::uint32_t>(0x12345678U).zeros(32)),
              "not a GGUF file (bad magic)");
    EXPECT_EQ(parse_error(Builder().header(0, 0, 1)), "GGUF version 1 is not supported (2 and 3 are)");
    EXPECT_EQ(parse_error(Builder().header(0, 1).str("k").put<std::uint32_t>(99).zeros(8)),
              "key k: unknown value type 99");
    EXPECT_EQ(
        parse_error(
            Builder().header(0, 1).str("k").put<std::uint32_t>(9).put<std::uint32_t>(9).put<std::uint64_t>(
                1)),
        "key k: arrays of arrays are not supported");
    EXPECT_EQ(
        parse_error(
            Builder().header(0, 1).str("k").put<std::uint32_t>(9).put<std::uint32_t>(10).put<std::uint64_t>(
                1ULL << 60)),
        "key k: array of 1152921504606846976 items runs past the end of the file");
    EXPECT_EQ(
        parse_error(Builder().header(0, 1).str("k").put<std::uint32_t>(7).put<std::uint8_t>(2).zeros(16)),
        "key k: boolean value 2 is neither 0 nor 1");
    EXPECT_EQ(parse_error(Builder()
                              .header(0, 2)
                              .str("k")
                              .put<std::uint32_t>(4)
                              .put<std::uint32_t>(1)
                              .str("k")
                              .put<std::uint32_t>(4)
                              .put<std::uint32_t>(1)),
              "duplicate key k");
    EXPECT_EQ(parse_error(one_tensor(4)), "tensor t is not aligned to 32 bytes");
    EXPECT_EQ(parse_error(one_tensor(64)), "tensor t runs past the end of the file");
    EXPECT_EQ(parse_error(one_tensor(0, 6)), "tensor t has type 6, which tunvord has no kernels for");
    // Ids are checked before the cast to a one-byte enum, so 258 doesn't wrap to Q4_0 (2).
    EXPECT_EQ(parse_error(one_tensor(0, 258)), "tensor t has type 258, which tunvord has no kernels for");
    EXPECT_EQ(parse_error(Builder().header(0, 1).str("k").put<std::uint32_t>(263).zeros(8)),
              "key k: unknown value type 263");
    EXPECT_EQ(parse_error(one_tensor(0, 8, 8)),
              "tensor t has rows of 8 values, not a whole number of Q8_0 blocks");
    EXPECT_EQ(parse_error(one_tensor(0, 0, 1ULL << 62)), "tensor t has a shape larger than the file");
}

TEST(Gguf, ScalarsAreWidened) {
    Builder b;
    b.header(0, 3);
    b.str("u8").put<std::uint32_t>(0).put<std::uint8_t>(200);
    b.str("i8").put<std::uint32_t>(1).put<std::int8_t>(-5);
    b.str("f32").put<std::uint32_t>(6).put<float>(0.5F);
    auto file = File::parse(b.bytes());
    ASSERT_TRUE(file) << file.error().message;
    EXPECT_EQ(file->get_uint("u8").value(), 200U);
    EXPECT_FALSE(file->get_uint("i8"));
    EXPECT_EQ(file->find("i8")->type, ValueType::i8);
    EXPECT_DOUBLE_EQ(file->get_float("i8").value(), -5.0);
    EXPECT_DOUBLE_EQ(file->get_float("f32").value(), 0.5);
}

}  // namespace
