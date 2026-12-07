#include "tunvord/model/model.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "tunvord/gguf/gguf.hpp"

namespace {

using tunvord::model::KvCache;
using tunvord::model::KvType;
using tunvord::model::Model;
using tunvord::model::Sequence;

constexpr std::string_view kFixtures = TUNVORD_FIXTURES;

tunvord::gguf::File open_fixture(std::string_view name) {
    auto file = tunvord::gguf::File::open(std::string(kFixtures) + "/" + std::string(name));
    if (!file) {
        throw std::runtime_error(file.error().message);
    }
    return std::move(*file);
}

std::vector<float> floats(const tunvord::gguf::File& file, const std::string& name) {
    const auto* t = file.tensor(name);
    if (t == nullptr) {
        throw std::runtime_error("missing " + name);
    }
    std::vector<float> out(t->data.size() / sizeof(float));
    std::memcpy(out.data(), t->data.data(), t->data.size());
    return out;
}

// The transformers reference for one token sequence of the tiny model.
struct Reference {
    std::vector<std::int32_t> tokens;
    std::vector<float> logits;  // [position][vocab]
    std::vector<float> hidden;  // [layer + 1][position][hidden]
};

Reference reference(std::size_t sequence) {
    static const auto file = open_fixture("tiny-qwen3-reference.gguf");
    const std::string i = std::to_string(sequence);
    Reference r;
    for (float t : floats(file, "tokens." + i)) {
        r.tokens.push_back(static_cast<std::int32_t>(t));
    }
    r.logits = floats(file, "logits." + i);
    r.hidden = floats(file, "hidden." + i);
    return r;
}

struct Outputs {
    std::vector<float> logits;
    std::vector<std::vector<float>> residuals;  // [layer][position * hidden + i]
};

Outputs run(const Model& model, const std::vector<std::int32_t>& tokens, KvType kv = KvType::f32,
            tunvord::kernels::ThreadPool* pool = nullptr) {
    const auto& c = model.config();
    KvCache cache(model.kv_shape(), 4, kv);
    Sequence sequence;
    auto scratch = model.make_scratch(pool);
    Outputs r;
    r.logits.resize(tokens.size() * c.vocab);
    r.residuals.assign(c.layers, std::vector<float>(tokens.size() * c.hidden));
    auto hook = [&](std::size_t layer, std::size_t position, std::span<const float> x) {
        std::copy(x.begin(), x.end(),
                  r.residuals[layer].begin() + static_cast<std::ptrdiff_t>(position * c.hidden));
    };
    auto ok = model.forward(cache, sequence, tokens, r.logits, scratch, hook);
    if (!ok) {
        throw std::runtime_error(ok.error().message);
    }
    return r;
}

double cosine(const float* a, const float* b, std::size_t n) {
    double ab = 0;
    double aa = 0;
    double bb = 0;
    for (std::size_t i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
    }
    return ab / std::sqrt(aa * bb);
}

std::size_t argmax(const float* v, std::size_t n) {
    return static_cast<std::size_t>(std::max_element(v, v + n) - v);
}

class TinyModel : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        file_ = new tunvord::gguf::File(open_fixture("tiny-qwen3-bf16.gguf"));
        auto model = Model::load(*file_, 128);
        ASSERT_TRUE(model) << model.error().message;
        model_ = new Model(std::move(*model));
    }
    static void TearDownTestSuite() {
        delete model_;
        delete file_;
    }
    static tunvord::gguf::File* file_;
    static Model* model_;
};
tunvord::gguf::File* TinyModel::file_ = nullptr;
Model* TinyModel::model_ = nullptr;

TEST_F(TinyModel, ReadsItsConfig) {
    const auto& c = model_->config();
    EXPECT_EQ(c.vocab, 320U);
    EXPECT_EQ(c.hidden, 64U);
    EXPECT_EQ(c.ffn, 128U);
    EXPECT_EQ(c.layers, 2U);
    EXPECT_EQ(c.heads, 4U);
    EXPECT_EQ(c.kv_heads, 2U);
    EXPECT_EQ(c.head_dim, 32U);
    EXPECT_DOUBLE_EQ(c.rope_theta, 1e6);
}

// The correctness check on the tiny model, with the bars the real models must meet: top-1 agrees
// everywhere, every logit within 0.05, and every layer's residual at cosine 0.99999 or better.
TEST_F(TinyModel, MatchesTransformersOnEverySequence) {
    const auto& c = model_->config();
    for (std::size_t s = 0; s < 4; ++s) {
        const Reference ref = reference(s);
        const Outputs got = run(*model_, ref.tokens);
        const std::size_t n = ref.tokens.size();
        float worst = 0;
        for (std::size_t p = 0; p < n; ++p) {
            const float* want = ref.logits.data() + p * c.vocab;
            const float* have = got.logits.data() + p * c.vocab;
            EXPECT_EQ(argmax(have, c.vocab), argmax(want, c.vocab)) << "sequence " << s << " position " << p;
            for (std::size_t v = 0; v < c.vocab; ++v) {
                worst = std::max(worst, std::fabs(have[v] - want[v]));
            }
        }
        EXPECT_LE(worst, 0.05F) << "sequence " << s;
        EXPECT_LE(worst, 1e-3F) << "sequence " << s << ": far closer is expected on a model this small";
        // hidden[l + 1] is the residual after layer l, except the last, which transformers
        // returns after the final norm.
        for (std::size_t l = 0; l + 1 < c.layers; ++l) {
            for (std::size_t p = 0; p < n; ++p) {
                const float* want = ref.hidden.data() + ((l + 1) * n + p) * c.hidden;
                const float* have = got.residuals[l].data() + p * c.hidden;
                EXPECT_GE(cosine(have, want, c.hidden), 0.99999) << "layer " << l << " position " << p;
            }
        }
    }
}

// Splitting the work over threads gives the same bits as running on one, for any thread count,
// with either KV type and both weight files.
// Reading hidden states needs only the layers up to the one read: the earlier layers' outputs are
// the same bits, and no logits are written.
TEST_F(TinyModel, ALayerLimitGivesTheSameEarlierLayersAndNoLogits) {
    const auto& c = model_->config();
    const auto ref = reference(0);
    const Outputs all = run(*model_, ref.tokens);

    KvCache cache(model_->kv_shape(), 4, KvType::f32);
    Sequence sequence;
    auto scratch = model_->make_scratch();
    std::vector<float> logits(c.vocab, -7.0F);
    std::vector<std::vector<float>> seen(c.layers);
    auto hook = [&](std::size_t layer, std::size_t, std::span<const float> x) {
        seen[layer].insert(seen[layer].end(), x.begin(), x.end());
    };
    ASSERT_TRUE(model_->forward(cache, sequence, ref.tokens, logits, scratch, hook, nullptr, 1));
    EXPECT_EQ(seen[0], all.residuals[0]);
    EXPECT_TRUE(seen[1].empty());
    EXPECT_TRUE(std::ranges::all_of(logits, [](float v) { return v == -7.0F; }));
    EXPECT_EQ(sequence.length, ref.tokens.size());

    Sequence other;
    auto too_many = model_->forward(cache, other, ref.tokens, logits, scratch, {}, nullptr, c.layers + 1);
    ASSERT_FALSE(too_many);
    EXPECT_NE(too_many.error().message.find("layers"), std::string::npos);
}

TEST_F(TinyModel, AnyThreadCountGivesTheSameBits) {
    const Reference ref = reference(3);  // 70 tokens: three KV blocks
    auto q8 = tunvord::gguf::File(open_fixture("tiny-qwen3-q8_0.gguf"));
    auto q8_model = Model::load(q8, 128);
    ASSERT_TRUE(q8_model);
    for (const Model* model : std::array<const Model*, 2>{model_, &*q8_model}) {
        for (KvType kv : {KvType::f32, KvType::f16}) {
            const Outputs one = run(*model, ref.tokens, kv);
            for (std::size_t threads : {2U, 3U, 4U, 7U}) {
                for (bool spin : {true, false}) {
                    tunvord::kernels::ThreadPool pool(threads, spin);
                    const Outputs many = run(*model, ref.tokens, kv, &pool);
                    ASSERT_EQ(0, std::memcmp(one.logits.data(), many.logits.data(),
                                             one.logits.size() * sizeof(float)))
                        << threads << " threads";
                    for (std::size_t l = 0; l < one.residuals.size(); ++l) {
                        ASSERT_EQ(0, std::memcmp(one.residuals[l].data(), many.residuals[l].data(),
                                                 one.residuals[l].size() * sizeof(float)))
                            << threads << " threads, layer " << l;
                    }
                }
            }
        }
    }
}

// Every instruction set this CPU has gives the scalar kernels' bits, end to end.
TEST_F(TinyModel, EveryInstructionSetGivesTheSameBits) {
    namespace k = tunvord::kernels;
    const Reference ref = reference(3);
    auto q8 = tunvord::gguf::File(open_fixture("tiny-qwen3-q8_0.gguf"));
    auto q8_model = Model::load(q8, 128);
    ASSERT_TRUE(q8_model);
    const k::Isa before = k::active_isa();
    for (const Model* model : std::array<const Model*, 2>{model_, &*q8_model}) {
        ASSERT_TRUE(k::set_isa(k::Isa::scalar));
        const Outputs scalar = run(*model, ref.tokens, KvType::f16);
        for (const k::Isa isa : {k::Isa::avx2, k::Isa::neon, k::Isa::neon_dot}) {
            if (!k::set_isa(isa)) {
                continue;
            }
            const Outputs simd = run(*model, ref.tokens, KvType::f16);
            EXPECT_EQ(0, std::memcmp(scalar.logits.data(), simd.logits.data(),
                                     scalar.logits.size() * sizeof(float)))
                << k::isa_name(isa);
        }
    }
    EXPECT_TRUE(k::set_isa(before));
}

// Running a sequence as one prompt, or a token at a time across calls, gives the same bits.
TEST_F(TinyModel, PromptAndTokenByTokenGiveTheSameBits) {
    const auto& c = model_->config();
    const Reference ref = reference(3);
    const Outputs whole = run(*model_, ref.tokens);

    KvCache cache(model_->kv_shape(), 4, KvType::f32);
    Sequence sequence;
    auto scratch = model_->make_scratch();
    std::vector<float> last(c.vocab);
    for (std::size_t p = 0; p < ref.tokens.size(); ++p) {
        ASSERT_TRUE(model_->forward(cache, sequence, std::span(ref.tokens).subspan(p, 1), last, scratch));
        for (std::size_t v = 0; v < c.vocab; ++v) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(last[v]),
                      std::bit_cast<std::uint32_t>(whole.logits[p * c.vocab + v]))
                << "position " << p;
        }
    }
    EXPECT_EQ(sequence.length, ref.tokens.size());
    EXPECT_EQ(sequence.blocks.size(), 3U);  // 70 positions in 32-token blocks
}

TEST_F(TinyModel, HalfPrecisionKvStaysClose) {
    const auto& c = model_->config();
    const Reference ref = reference(3);
    const Outputs f32 = run(*model_, ref.tokens, KvType::f32);
    const Outputs f16 = run(*model_, ref.tokens, KvType::f16);
    float worst = 0;
    for (std::size_t i = 0; i < f32.logits.size(); ++i) {
        worst = std::max(worst, std::fabs(f32.logits[i] - f16.logits[i]));
    }
    EXPECT_LT(worst, 0.05F);
    EXPECT_GT(worst, 0.0F);  // it really did store halves
    (void)c;
}

TEST_F(TinyModel, AFullCacheLeavesTheSequenceAsItWas) {
    KvCache cache(model_->kv_shape(), 1, KvType::f32);
    Sequence sequence;
    auto scratch = model_->make_scratch();
    std::vector<std::int32_t> tokens(33, 5);
    std::vector<float> logits(model_->config().vocab);
    auto result = model_->forward(cache, sequence, tokens, logits, scratch);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().message, "the KV cache is full");
    EXPECT_EQ(sequence.length, 0U);
    EXPECT_TRUE(sequence.blocks.empty());
    EXPECT_EQ(cache.free_blocks(), 1U);
}

TEST_F(TinyModel, RejectsTokensOutsideTheVocabulary) {
    KvCache cache(model_->kv_shape(), 1, KvType::f32);
    Sequence sequence;
    auto scratch = model_->make_scratch();
    std::vector<std::int32_t> tokens = {1, 320};
    std::vector<float> logits(model_->config().vocab);
    auto result = model_->forward(cache, sequence, tokens, logits, scratch);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().message, "token id 320 is outside the vocabulary");
}

TEST(Model, TheQ8_0FileAgreesWithBf16OnClearTopTokens) {
    const auto bf16_file = open_fixture("tiny-qwen3-bf16.gguf");
    const auto q8_file = open_fixture("tiny-qwen3-q8_0.gguf");
    auto bf16 = Model::load(bf16_file, 128);
    auto q8 = Model::load(q8_file, 128);
    ASSERT_TRUE(bf16 && q8);
    const auto& c = bf16->config();
    const Reference ref = reference(3);
    const Outputs a = run(*bf16, ref.tokens);
    const Outputs b = run(*q8, ref.tokens);
    for (std::size_t p = 0; p < ref.tokens.size(); ++p) {
        std::vector<float> row(a.logits.begin() + static_cast<std::ptrdiff_t>(p * c.vocab),
                               a.logits.begin() + static_cast<std::ptrdiff_t>((p + 1) * c.vocab));
        std::vector<float> sorted = row;
        std::ranges::sort(sorted, std::greater<>());
        if (sorted[0] - sorted[1] > 0.5F) {
            EXPECT_EQ(argmax(b.logits.data() + p * c.vocab, c.vocab), argmax(row.data(), c.vocab)) << p;
        }
    }
}

}  // namespace
