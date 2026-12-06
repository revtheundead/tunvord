#include "tunvord/intervene/intervene.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "tunvord/gguf/gguf.hpp"
#include "tunvord/model/kv_cache.hpp"

namespace {

using tunvord::intervene::Behaviour;
using tunvord::intervene::ConceptOp;
using tunvord::intervene::HookSite;
using tunvord::intervene::Json;
using tunvord::intervene::NeuronOp;
using tunvord::intervene::Pipeline;
using tunvord::intervene::Schedule;
using tunvord::intervene::Segment;
using tunvord::intervene::Target;
using tunvord::intervene::TransplantOp;
using tunvord::model::Site;

constexpr std::string_view kFixtures = TUNVORD_FIXTURES;

const Target& target() {
    static const Target t{"Tiny", "abc", 4, 8, 16};
    return t;
}

std::vector<float> ramp(std::size_t n, float scale = 1) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = scale * static_cast<float>(i + 1);
    }
    return v;
}

TEST(Schedule, SelectsItsRangeAndEveryNth) {
    Schedule s;
    s.begin = 2;
    s.end = 9;
    s.every_n = 3;
    std::vector<std::size_t> picked;
    for (std::size_t i = 0; i < 12; ++i) {
        if (s.selects(i)) {
            picked.push_back(i);
        }
    }
    EXPECT_EQ(picked, (std::vector<std::size_t>{2, 5, 8}));
}

TEST(Schedule, AFractionPicksTheSamePositionsEveryTime) {
    Schedule s;
    s.fraction = 0.3;
    s.seed = 42;
    std::size_t count = 0;
    std::vector<bool> first;
    for (std::size_t i = 0; i < 10000; ++i) {
        first.push_back(s.selects(i));
        count += first.back() ? 1U : 0U;
    }
    EXPECT_NEAR(static_cast<double>(count) / 10000, 0.3, 0.02);
    for (std::size_t i = 0; i < 10000; ++i) {
        EXPECT_EQ(s.selects(i), first[i]);
    }
    s.seed = 43;
    std::size_t same = 0;
    for (std::size_t i = 0; i < 10000; ++i) {
        same += s.selects(i) == first[i] ? 1U : 0U;
    }
    EXPECT_LT(same, 9000U) << "another seed picks other positions";
}

TEST(Schedule, RoundTripsThroughJsonAndRefusesBadFields) {
    Schedule s;
    s.segment = Segment::answer;
    s.begin = 1;
    s.end = 5;
    s.every_n = 2;
    s.fraction = 0.5;
    s.seed = 7;
    auto back = Schedule::from_json(s.to_json());
    ASSERT_TRUE(back) << back.error().message;
    EXPECT_EQ(back->segment, Segment::answer);
    EXPECT_EQ(back->end, 5U);
    EXPECT_EQ(back->seed, 7U);
    EXPECT_FALSE(Schedule::from_json({{"segment", "everything"}}));
    EXPECT_FALSE(Schedule::from_json({{"tokens", {4, 2}}}));
    EXPECT_FALSE(Schedule::from_json({{"fraction", 0}}));
    EXPECT_FALSE(Schedule::from_json({{"regex", "x"}}));
}

TEST(HookSite, ParsesTheNamesOpsWrite) {
    auto a = HookSite::parse("blocks.12.hook_resid_post");
    ASSERT_TRUE(a);
    EXPECT_EQ(a->layer, 12U);
    EXPECT_EQ(a->site, Site::resid_post);
    auto b = HookSite::parse("blocks.3.mlp.hook_post");
    ASSERT_TRUE(b);
    EXPECT_EQ(b->name(), "blocks.3.mlp.hook_post");
    EXPECT_FALSE(HookSite::parse("blocks.x.hook_resid_post"));
    EXPECT_FALSE(HookSite::parse("blocks.1.attn.hook_z"));
    EXPECT_FALSE(HookSite::parse("layers.1.hook_resid_post"));
}

TEST(Ops, AConceptAddsStrengthTimesNormAlongItsUnitDirection) {
    ConceptOp op(1, {3, 4}, 10, 0.5F);  // unit direction (0.6, 0.8)
    std::vector<float> x{1, 1};
    op.apply({1, Site::resid_post}, 0, x);
    EXPECT_FLOAT_EQ(x[0], 1 + 0.5F * 10 * 0.6F);
    EXPECT_FLOAT_EQ(x[1], 1 + 0.5F * 10 * 0.8F);
}

TEST(Ops, NeuronModesChangeOnlyTheirNeuronsInTheirLayer) {
    const std::vector<NeuronOp::Neuron> list{{2, 1, 0.5F}, {1, 3, 2}};
    auto run = [&](NeuronOp::Mode mode, std::size_t layer) {
        NeuronOp op(list, mode, 4);
        std::vector<float> x{1, 2, 3, 4};
        op.apply({layer, Site::mlp_post}, 0, x);
        return x;
    };
    EXPECT_EQ(run(NeuronOp::Mode::off, 2), (std::vector<float>{1, 0, 3, 4}));
    EXPECT_EQ(run(NeuronOp::Mode::clamp, 1), (std::vector<float>{1, 2, 3, 4}));
    EXPECT_EQ(run(NeuronOp::Mode::amplify, 2), (std::vector<float>{1, 8, 3, 4}));
    EXPECT_EQ(run(NeuronOp::Mode::add, 1), (std::vector<float>{1, 2, 3, 12}));
    EXPECT_EQ(run(NeuronOp::Mode::off, 0), (std::vector<float>{1, 2, 3, 4}));
    NeuronOp op(list, NeuronOp::Mode::off, 0);
    ASSERT_EQ(op.sites().size(), 2U);
    EXPECT_EQ(op.sites()[0].layer, 1U) << "sites come in layer order";
}

TEST(Ops, ATransplantBlendsItsRowsIntoItsSpan) {
    TransplantOp op(0, 5, {10, 20, 30, 40}, 2, 0.25F);
    EXPECT_EQ(op.schedule.segment, Segment::prompt);
    EXPECT_TRUE(op.schedule.selects(6));
    EXPECT_FALSE(op.schedule.selects(7));
    std::vector<float> x{0, 0};
    op.apply({0, Site::resid_post}, 6, x);
    EXPECT_FLOAT_EQ(x[0], 7.5F);
    EXPECT_FLOAT_EQ(x[1], 10);
}

// Records the offsets an op is applied at.
class Recorder final : public tunvord::intervene::Op {
  public:
    explicit Recorder(Schedule s) { schedule = s; }
    [[nodiscard]] std::string_view name() const noexcept override { return "recorder"; }
    [[nodiscard]] std::vector<HookSite> sites() const override { return {{0, Site::resid_post}}; }
    void apply(const HookSite&, std::size_t offset, std::span<float> values) const override {
        seen->push_back(offset);
        values[0] += 1;
    }
    [[nodiscard]] Json params() const override { return Json::object(); }
    [[nodiscard]] std::map<std::string, std::vector<float>> tensors() const override { return {}; }
    std::shared_ptr<std::vector<std::size_t>> seen = std::make_shared<std::vector<std::size_t>>();
};

TEST(Pipeline, OffsetsCountFromEachSegmentsFirstToken) {
    auto offsets = [](Segment segment) {
        Schedule s;
        s.segment = segment;
        auto op = std::make_shared<Recorder>(s);
        Pipeline p({op}, 2);
        std::vector<float> x{0};
        // Prompt 0-3, thinking 4-6, answer 7-8.
        for (std::size_t pos = 0; pos < 9; ++pos) {
            if (pos == 4) {
                p.enter(Segment::thinking, pos);
            }
            if (pos == 7) {
                p.enter(Segment::answer, pos);
            }
            p.edit(0, Site::resid_post, pos, x);
        }
        return *op->seen;
    };
    EXPECT_EQ(offsets(Segment::prompt), (std::vector<std::size_t>{0, 1, 2, 3}));
    EXPECT_EQ(offsets(Segment::generated), (std::vector<std::size_t>{0, 1, 2, 3, 4}));
    EXPECT_EQ(offsets(Segment::thinking), (std::vector<std::size_t>{0, 1, 2}));
    EXPECT_EQ(offsets(Segment::answer), (std::vector<std::size_t>{0, 1}));
}

TEST(Pipeline, OpsAtOneSiteRunInOrder) {
    Schedule all;
    all.segment = Segment::prompt;
    auto first = std::make_shared<ConceptOp>(0, std::vector<float>{1}, 1, 1);  // +1
    first->schedule = all;
    auto second =
        std::make_shared<NeuronOp>(std::vector<NeuronOp::Neuron>{{0, 0, 1}}, NeuronOp::Mode::amplify, 3);
    second->schedule = all;
    Pipeline p({first, second}, 1);
    EXPECT_TRUE(p.edits(0, Site::resid_post));
    EXPECT_TRUE(p.edits(0, Site::mlp_post));
    EXPECT_FALSE(p.edits(1, Site::resid_post));
    std::vector<float> x{1};
    p.edit(0, Site::resid_post, 0, x);
    p.edit(0, Site::mlp_post, 0, x);
    EXPECT_FLOAT_EQ(x[0], 6);
}

Json concept_manifest() {
    return {{"schema_version", "1.0"},
            {"name", "calm sea"},
            {"ops",
             {{{"op", "concept"},
               {"site", "blocks.2.hook_resid_post"},
               {"params", {{"strength", 0.27}, {"norm", 3.5}}},
               {"tensors", {{"direction", ramp(8)}}}},
              {{"op", "neurons"},
               {"params", {{"mode", "add"}, {"strength", 9.5}, {"neurons", {{1, 4, 0.25}, {3, 15}}}}},
               {"schedule", {{"segment", "answer"}, {"fraction", 0.5}, {"seed", 3}}}},
              {{"op", "transplant"},
               {"site", "blocks.0.hook_resid_post"},
               {"params", {{"alpha", 1.0}, {"begin", 2}, {"rows", 2}}},
               {"tensors", {{"source", ramp(16, 0.5F)}}}}}}};
}

TEST(Behaviour, ReadsAManifestAndNamesItsHooks) {
    auto loaded = tunvord::intervene::from_manifest(concept_manifest(), target());
    ASSERT_TRUE(loaded) << loaded.error().message;
    const Behaviour& b = loaded->behaviour;
    EXPECT_EQ(b.base_model, "Tiny") << "no base model means the served one";
    ASSERT_EQ(b.ops.size(), 3U);
    EXPECT_EQ(b.hooks(), (std::vector<std::string>{"blocks.0.hook_resid_post", "blocks.1.mlp.hook_post",
                                                   "blocks.2.hook_resid_post", "blocks.3.mlp.hook_post"}));
    EXPECT_TRUE(b.edits_prompt()) << "the transplant writes prompt positions";
    EXPECT_TRUE(loaded->warnings.empty());
}

TEST(Behaviour, RoundTripsThroughItsFileFormWithTheSameHash) {
    auto loaded = tunvord::intervene::from_manifest(concept_manifest(), target());
    ASSERT_TRUE(loaded) << loaded.error().message;
    const auto tensors = loaded->behaviour.named_tensors();
    EXPECT_EQ(tensors.size(), 2U);
    auto lookup = [&](std::string_view ref) -> std::optional<std::vector<float>> {
        const auto t = tensors.find(std::string(ref));
        return t == tensors.end() ? std::nullopt : std::optional(t->second);
    };
    auto back = tunvord::intervene::from_manifest(loaded->behaviour.manifest(false), target(), lookup);
    ASSERT_TRUE(back) << back.error().message;
    EXPECT_EQ(back->behaviour.canonical(), loaded->behaviour.canonical());
    EXPECT_EQ(back->behaviour.name, "calm sea");
    EXPECT_EQ(back->behaviour.manifest(true), loaded->behaviour.manifest(true));
}

TEST(Behaviour, AnyChangeToAnOpChangesTheHash) {
    auto a = tunvord::intervene::from_manifest(concept_manifest(), target());
    Json m = concept_manifest();
    m["ops"][0]["params"]["strength"] = 0.28;
    auto b = tunvord::intervene::from_manifest(m, target());
    m = concept_manifest();
    m["name"] = "another name";
    auto c = tunvord::intervene::from_manifest(m, target());
    ASSERT_TRUE(a && b && c);
    EXPECT_NE(a->behaviour.canonical(), b->behaviour.canonical());
    EXPECT_EQ(a->behaviour.canonical(), c->behaviour.canonical()) << "the name isn't part of what runs";
}

TEST(Behaviour, LooksUpTensorsByReference) {
    Json m = concept_manifest();
    m["ops"][0]["tensors"]["direction"] = "sha256:feed";
    auto lookup = [](std::string_view ref) -> std::optional<std::vector<float>> {
        if (ref == "sha256:feed") {
            return ramp(8);
        }
        return std::nullopt;
    };
    EXPECT_TRUE(tunvord::intervene::from_manifest(m, target(), lookup));
    m["ops"][0]["tensors"]["direction"] = "sha256:dead";
    auto missing = tunvord::intervene::from_manifest(m, target(), lookup);
    ASSERT_FALSE(missing);
    EXPECT_NE(missing.error().message.find("doesn't have"), std::string::npos);
}

TEST(Behaviour, RefusesWhatItCantRunSafely) {
    auto refused = [](const std::function<void(Json&)>& change, std::string_view why) {
        Json m = concept_manifest();
        change(m);
        auto r = tunvord::intervene::from_manifest(m, target());
        if (r) {
            return std::string("accepted");
        }
        return r.error().message.find(why) == std::string::npos ? "wrong reason: " + r.error().message : "";
    };
    EXPECT_EQ(refused([](Json& m) { m["ops"][0]["op"] = "rotate"; }, "doesn't know"), "");
    EXPECT_EQ(refused([](Json& m) { m["mystery"] = 1; }, "unknown field"), "");
    EXPECT_EQ(refused([](Json& m) { m["ops"][0]["params"]["gain"] = 1; }, "unknown field"), "");
    EXPECT_EQ(refused([](Json& m) { m["schema_version"] = "2.0"; }, "schema 2.0"), "");
    EXPECT_EQ(refused([](Json& m) { m["base_model"] = "Other"; }, "made for Other"), "");
    EXPECT_EQ(
        refused([](Json& m) { m["ops"][0]["site"] = "blocks.9.hook_resid_post"; }, "isn't in this model"),
        "");
    EXPECT_EQ(refused([](Json& m) { m["hooks"] = {"blocks.4.mlp.hook_post"}; }, "doesn't have"), "");
    EXPECT_EQ(refused([](Json& m) { m["ops"][0]["tensors"]["direction"] = ramp(7); }, "needs 8"), "");
    EXPECT_EQ(refused([](Json& m) { m["ops"][0]["params"]["strength"] = "a lot"; }, "must be a number"), "");
    EXPECT_EQ(refused([](Json& m) { m["ops"][0]["params"]["norm"] = 0; }, "more than 0"), "");
    EXPECT_EQ(refused([](Json& m) { m["ops"][1]["params"]["neurons"] = {{1, 16}}; }, "isn't in this model"),
              "");
    EXPECT_EQ(refused([](Json& m) { m["ops"][1]["params"]["mode"] = "boost"; }, "mode"), "");
    EXPECT_EQ(refused([](Json& m) { m["ops"][2]["schedule"] = Json::object(); }, "not a schedule"), "");
    EXPECT_EQ(refused([](Json& m) { m["ops"][2]["params"]["rows"] = 3; }, "needs 24"), "");
    EXPECT_EQ(refused(
                  [](Json& m) {
                      m["ops"] = Json::array({m["ops"][0]});
                      for (int i = 0; i < 64; ++i) {
                          m["ops"].push_back(m["ops"][0]);
                      }
                  },
                  "at most"),
              "");
    // Strength isn't limited: any finite value runs.
    EXPECT_EQ(refused([](Json& m) { m["ops"][0]["params"]["strength"] = -250.0; }, ""), "accepted");
}

TEST(Behaviour, ANewerMinorVersionSkipsWhatItAddsAndSaysSo) {
    Json m = concept_manifest();
    m["schema_version"] = "1.3";
    m["colour"] = "blue";
    auto r = tunvord::intervene::from_manifest(m, target());
    ASSERT_TRUE(r) << r.error().message;
    ASSERT_EQ(r->warnings.size(), 1U);
}

TEST(Behaviour, AnotherFileOfTheSameModelLoadsWithAWarning) {
    Json m = concept_manifest();
    m["model_sha256"] = "another";
    auto r = tunvord::intervene::from_manifest(m, target());
    ASSERT_TRUE(r) << r.error().message;
    ASSERT_EQ(r->warnings.size(), 1U);
}

// On the tiny model: the write path changes exactly what it should, and nothing when it is idle.
class TinyModel : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        auto file = tunvord::gguf::File::open(std::string(kFixtures) + "/tiny-qwen3-bf16.gguf");
        ASSERT_TRUE(file) << file.error().message;
        file_ = new tunvord::gguf::File(std::move(*file));
        auto model = tunvord::model::Model::load(*file_, 64);
        ASSERT_TRUE(model) << model.error().message;
        model_ = new tunvord::model::Model(std::move(*model));
    }
    static void TearDownTestSuite() {
        delete model_;
        delete file_;
    }

    struct Run {
        std::vector<float> logits;                  // last token
        std::vector<std::vector<float>> residuals;  // [layer][position * hidden]
    };
    static Run run(std::span<const std::int32_t> tokens, const tunvord::model::Editor* editor) {
        const auto& c = model_->config();
        tunvord::model::KvCache cache(model_->kv_shape(), 4, tunvord::model::KvType::f32);
        tunvord::model::Sequence sequence;
        auto scratch = model_->make_scratch();
        Run r;
        r.logits.resize(c.vocab);
        r.residuals.assign(c.layers, std::vector<float>(tokens.size() * c.hidden));
        auto hook = [&](std::size_t layer, std::size_t position, std::span<const float> x) {
            std::ranges::copy(x,
                              r.residuals[layer].begin() + static_cast<std::ptrdiff_t>(position * c.hidden));
        };
        auto ok = model_->forward(cache, sequence, tokens, r.logits, scratch, hook, editor);
        EXPECT_TRUE(ok);
        return r;
    }

    static tunvord::gguf::File* file_;
    static tunvord::model::Model* model_;
};
tunvord::gguf::File* TinyModel::file_ = nullptr;
tunvord::model::Model* TinyModel::model_ = nullptr;

constexpr std::array<std::int32_t, 6> kTokens{5, 17, 3, 42, 8, 11};

TEST_F(TinyModel, AnEmptyPipelineChangesNothing) {
    const Pipeline idle({}, model_->config().layers);
    EXPECT_EQ(run(kTokens, &idle).logits, run(kTokens, nullptr).logits);
}

TEST_F(TinyModel, AConceptAtStrengthZeroChangesNothingAndOtherwiseMovesItsLayer) {
    const auto& c = model_->config();
    const Run plain = run(kTokens, nullptr);
    Schedule prompt;
    prompt.segment = Segment::prompt;
    auto zero = std::make_shared<ConceptOp>(1, ramp(c.hidden), 2, 0);
    zero->schedule = prompt;
    EXPECT_EQ(run(kTokens, std::make_unique<Pipeline>(
                               std::vector<std::shared_ptr<const tunvord::intervene::Op>>{zero}, c.layers)
                               .get())
                  .logits,
              plain.logits);

    auto push = std::make_shared<ConceptOp>(1, ramp(c.hidden), 2, 0.5F);
    push->schedule = prompt;
    const Pipeline p({push}, c.layers);
    const Run edited = run(kTokens, &p);
    // Layer 0 is before the site; layer 1's stream moved by exactly 0.5 * 2 * unit direction.
    EXPECT_EQ(edited.residuals[0], plain.residuals[0]);
    std::vector<float> unit = ramp(c.hidden);
    double length = 0;
    for (float v : unit) {
        length += static_cast<double>(v) * v;
    }
    for (std::size_t i = 0; i < c.hidden; ++i) {
        EXPECT_NEAR(edited.residuals[1][i] - plain.residuals[1][i], 1.0 * unit[i] / std::sqrt(length), 1e-4);
    }
    EXPECT_NE(edited.logits, plain.logits);
}

TEST_F(TinyModel, ATransplantOfAPromptsOwnStatesChangesNothing) {
    const auto& c = model_->config();
    const Run plain = run(kTokens, nullptr);
    // Positions 2 and 3 after layer 0 (the tiny model has two layers), taken from the same prompt: blending
    // them in is a no-op.
    std::vector<float> rows(plain.residuals[0].begin() + static_cast<std::ptrdiff_t>(2 * c.hidden),
                            plain.residuals[0].begin() + static_cast<std::ptrdiff_t>(4 * c.hidden));
    auto same = std::make_shared<TransplantOp>(0, 2, rows, c.hidden, 1.0F);
    const Pipeline p({same}, c.layers);
    const Run edited = run(kTokens, &p);
    for (std::size_t i = 0; i < c.vocab; ++i) {
        EXPECT_NEAR(edited.logits[i], plain.logits[i], 1e-5);
    }

    // From another prompt it changes the target's later positions, not its earlier ones.
    const std::vector<std::int32_t> other{9, 30, 31, 32, 8, 11};
    const Run source = run(other, nullptr);
    std::vector<float> foreign(source.residuals[0].begin() + static_cast<std::ptrdiff_t>(2 * c.hidden),
                               source.residuals[0].begin() + static_cast<std::ptrdiff_t>(4 * c.hidden));
    auto moved = std::make_shared<TransplantOp>(0, 2, foreign, c.hidden, 1.0F);
    const Pipeline q({moved}, c.layers);
    const Run grafted = run(kTokens, &q);
    const auto pos = [&](std::size_t layer, std::size_t at) {
        return std::vector<float>(
            grafted.residuals[layer].begin() + static_cast<std::ptrdiff_t>(at * c.hidden),
            grafted.residuals[layer].begin() + static_cast<std::ptrdiff_t>((at + 1) * c.hidden));
    };
    EXPECT_EQ(pos(0, 1),
              std::vector<float>(plain.residuals[0].begin() + static_cast<std::ptrdiff_t>(c.hidden),
                                 plain.residuals[0].begin() + static_cast<std::ptrdiff_t>(2 * c.hidden)));
    EXPECT_EQ(pos(0, 2),
              std::vector<float>(foreign.begin(), foreign.begin() + static_cast<std::ptrdiff_t>(c.hidden)));
    EXPECT_NE(grafted.logits, plain.logits);
}

TEST_F(TinyModel, SwitchingNeuronsOffChangesTheReply) {
    const auto& c = model_->config();
    Schedule prompt;
    prompt.segment = Segment::prompt;
    std::vector<NeuronOp::Neuron> all;
    all.reserve(c.ffn);
    for (std::size_t i = 0; i < c.ffn; ++i) {
        all.push_back({0, i, 1});
    }
    auto off = std::make_shared<NeuronOp>(all, NeuronOp::Mode::off, 0);
    off->schedule = prompt;
    const Pipeline p({off}, c.layers);
    const Run plain = run(kTokens, nullptr);
    const Run edited = run(kTokens, &p);
    // With every layer-0 neuron off, layer 0's MLP adds nothing: its output is the stream after
    // attention, so it differs from the unedited one.
    EXPECT_NE(edited.residuals[0], plain.residuals[0]);
    EXPECT_NE(edited.logits, plain.logits);
}

}  // namespace
