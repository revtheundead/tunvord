#include "tunvord/intervene/control_vector.hpp"

#include <cstring>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace tunvord::intervene {
namespace {

std::span<const std::byte> bytes_of(const std::string& s) {
    return std::as_bytes(std::span(s.data(), s.size()));
}

Target tiny() { return {"Qwen3-Tiny", "sha", 4, 3, 8}; }

ControlVector three_layers() {
    ControlVector v;
    v.model_hint = "qwen3";
    v.directions[1] = {1.0F, -2.0F, 0.5F};
    v.directions[2] = {0.25F, 0.0F, 3.0F};
    v.directions[3] = {-1.0F, 1.0F, 1.0F};
    return v;
}

TEST(ControlVector, WritesWhatItReads) {
    const auto v = three_layers();
    const auto file = write_control_vector(v);
    ASSERT_EQ(file.substr(0, 4), "GGUF");
    EXPECT_EQ(file.size() % 32, 0U);
    const auto back = read_control_vector(bytes_of(file));
    ASSERT_TRUE(back) << back.error().message;
    EXPECT_EQ(back->model_hint, "qwen3");
    EXPECT_EQ(back->directions, v.directions);
}

TEST(ControlVector, RefusesWhatLlamaCppRefuses) {
    auto file = write_control_vector(three_layers());
    auto zero = file;
    zero.replace(zero.find("direction.1"), 11, "direction.0");
    EXPECT_FALSE(read_control_vector(bytes_of(zero)));

    auto ragged = three_layers();
    ragged.directions[2].push_back(1.0F);
    EXPECT_FALSE(read_control_vector(bytes_of(write_control_vector(ragged))));

    auto other = file;
    other.replace(other.find("controlvector"), 13, "llamallamallx");
    EXPECT_FALSE(read_control_vector(bytes_of(other)));
    // Cut into the last direction's values, not just its padding.
    EXPECT_FALSE(read_control_vector(bytes_of(file.substr(0, file.size() - 24))));
}

TEST(ControlVector, ImportsWithLlamaCppsScaleAndRange) {
    auto v = three_layers();
    v.directions[4] = {9.0F, 9.0F, 9.0F};  // after the last layer: read, never applied
    const auto all = import_control_vector(v, 0.5F, {}, tiny(), "cv");
    ASSERT_TRUE(all) << all.error().message;
    ASSERT_EQ(all->behaviour.ops.size(), 3U);
    ASSERT_EQ(all->warnings.size(), 1U);
    EXPECT_NE(all->warnings[0].find("never applies"), std::string::npos);
    EXPECT_TRUE(all->behaviour.edits_prompt());

    // Adds scale * direction.N after layer N, at a prompt position too.
    Pipeline pipeline(all->behaviour.ops, tiny().layers);
    std::vector<float> x = {1.0F, 1.0F, 1.0F};
    ASSERT_TRUE(pipeline.edits(2, model::Site::resid_post));
    EXPECT_FALSE(pipeline.edits(0, model::Site::resid_post));
    pipeline.edit(2, model::Site::resid_post, 0, x);
    EXPECT_EQ(x, (std::vector<float>{1.125F, 1.0F, 2.5F}));

    const auto middle = import_control_vector(v, 1.0F, {2, 2}, tiny(), "cv");
    ASSERT_TRUE(middle);
    ASSERT_EQ(middle->behaviour.ops.size(), 1U);
    EXPECT_EQ(middle->behaviour.ops[0]->sites()[0].layer, 2U);

    EXPECT_FALSE(import_control_vector(v, 1.0F, {3, 2}, tiny(), "cv"));
    auto past = v;
    past.directions[5] = {1.0F, 1.0F, 1.0F};
    EXPECT_FALSE(import_control_vector(past, 1.0F, {}, tiny(), "cv"));
    const Target wide{"Qwen3-Tiny", "sha", 4, 4, 8};
    EXPECT_FALSE(import_control_vector(v, 1.0F, {}, wide, "cv"));
}

TEST(ControlVector, RoundTripsThroughABehaviourManifest) {
    const auto v = three_layers();
    const auto imported = import_control_vector(v, 1.0F, {}, tiny(), "cv");
    ASSERT_TRUE(imported);
    const auto again = from_manifest(imported->behaviour.manifest(true), tiny());
    ASSERT_TRUE(again) << again.error().message;
    const auto out = export_control_vector(again->behaviour, tiny(), "qwen3");
    ASSERT_TRUE(out) << out.error().message;
    EXPECT_TRUE(out->warnings.empty());
    EXPECT_EQ(write_control_vector(out->vector), write_control_vector(v));
}

TEST(ControlVector, ExportsConceptsAndRefusesOtherOps) {
    Behaviour b;
    auto concept_op = std::make_shared<ConceptOp>(1, std::vector<float>{0.0F, 2.0F, 0.0F}, 4.0F, 0.5F);
    auto vector_op = std::make_shared<VectorOp>(1, std::vector<float>{1.0F, 1.0F, 1.0F}, 2.0F);
    vector_op->schedule.segment = Segment::all;
    b.ops = {concept_op, vector_op};
    const auto out = export_control_vector(b, tiny(), "qwen3");
    ASSERT_TRUE(out) << out.error().message;
    EXPECT_EQ(out->vector.directions.at(1), (std::vector<float>{2.0F, 4.0F, 2.0F}));
    ASSERT_EQ(out->warnings.size(), 1U);  // the concept runs on generated positions only
    EXPECT_NE(out->warnings[0].find("generated"), std::string::npos);

    Behaviour neurons;
    neurons.ops = {
        std::make_shared<NeuronOp>(std::vector<NeuronOp::Neuron>{{1, 0, 1.0F}}, NeuronOp::Mode::off, 0.0F)};
    EXPECT_FALSE(export_control_vector(neurons, tiny(), "qwen3"));
    Behaviour first;
    first.ops = {std::make_shared<VectorOp>(0, std::vector<float>{1.0F, 1.0F, 1.0F}, 1.0F)};
    EXPECT_FALSE(export_control_vector(first, tiny(), "qwen3"));
}

// A vector made by llama.cpp's cvector-generator from Qwen3-0.6B: reading, importing and
// exporting it gives back the same bytes.
TEST(ControlVector, RoundTripsAFileMadeByLlamaCpp) {
    std::ifstream in(std::string(TUNVORD_FIXTURES) + "/qwen3-0_6b-happy.cvec.gguf", std::ios::binary);
    ASSERT_TRUE(in) << "fixture missing";
    const std::string file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto v = read_control_vector(bytes_of(file));
    ASSERT_TRUE(v) << v.error().message;
    EXPECT_EQ(v->model_hint, "qwen3");
    EXPECT_EQ(v->hidden(), 1024U);
    ASSERT_EQ(v->directions.size(), 27U);
    EXPECT_EQ(v->directions.begin()->first, 1U);
    EXPECT_EQ(v->directions.rbegin()->first, 27U);

    const Target qwen{"Qwen3-0.6B", "sha", 28, 1024, 3072};
    const auto imported = import_control_vector(*v, 1.0F, {}, qwen, "happy");
    ASSERT_TRUE(imported) << imported.error().message;
    EXPECT_TRUE(imported->warnings.empty());
    const auto out = export_control_vector(imported->behaviour, qwen, "qwen3");
    ASSERT_TRUE(out) << out.error().message;
    EXPECT_EQ(write_control_vector(out->vector), file);
}

}  // namespace
}  // namespace tunvord::intervene
