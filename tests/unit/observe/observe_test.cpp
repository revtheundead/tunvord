#include "tunvord/observe/observe.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

namespace obs = tunvord::observe;

std::span<const std::byte> bytes_of(const std::string& s) { return std::as_bytes(std::span(s)); }

std::string file_with(const std::string& header, const std::string& data = {}) {
    const std::uint64_t n = header.size();
    std::string out(sizeof n, '\0');
    std::memcpy(out.data(), &n, sizeof n);
    return out + header + data;
}

TEST(SafeTensors, AWrittenFileReadsBack) {
    const auto path = std::filesystem::path(testing::TempDir()) / "observe_test.safetensors";
    obs::SafeTensorsWriter writer;
    const std::vector<float> values{1.5F, -2.0F, 0.0F, 3.25F, 4.0F, 5.0F};
    const std::vector<std::int32_t> ids{7, 8};
    writer.add("ids", ids, {2});
    writer.add("residuals", values, {2, 3});
    ASSERT_TRUE(writer.finish(path, {{"note", "hello"}}));
    EXPECT_TRUE(writer.empty());

    std::ifstream in(path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto file = obs::SafeTensors::parse(bytes_of(text));
    ASSERT_TRUE(file) << file.error().message;
    EXPECT_EQ(file->metadata.at("note"), "hello");
    EXPECT_EQ(file->tensors.at("residuals").shape, (std::vector<std::size_t>{2, 3}));
    EXPECT_EQ(*file->tensors.at("residuals").floats(), values);
    EXPECT_FALSE(file->tensors.at("ids").floats());
    std::filesystem::remove(path);
}

TEST(SafeTensors, BadFilesAreErrors) {
    const std::string four(4, '\0');
    for (const std::string& bad : {
             std::string("short"),
             std::string(8, '\xff'),
             file_with("not json"),
             file_with("[]"),
             file_with(R"({"__metadata__":[]})"),
             file_with(R"({"__metadata__":{"a":1}})"),
             file_with(R"({"w":1})"),
             file_with(R"({"w":{"dtype":"F32","shape":[1]}})", four),
             file_with(R"({"w":{"dtype":"Q9","shape":[1],"data_offsets":[0,4]}})", four),
             file_with(R"({"w":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}})", four),
             file_with(R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}})", four),
             file_with(R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", four),
             file_with(R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}})", four),
             file_with(R"({"w":{"dtype":"F32","shape":[4611686018427387905,4],"data_offsets":[0,4]}})", four),
         }) {
        EXPECT_FALSE(obs::SafeTensors::parse(bytes_of(bad))) << bad;
    }
    EXPECT_TRUE(obs::SafeTensors::parse(
        bytes_of(file_with(R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})", four))));
}

TEST(Observer, NothingListeningMeansNoHook) { EXPECT_FALSE(static_cast<bool>(obs::Observer(4).hook())); }

TEST(Observer, ConsumersGetOnlyTheirLayersAndForgetOnRollback) {
    auto capture = std::make_shared<obs::ResidualCapture>(std::vector<std::size_t>{1, 3}, 2);
    obs::Observer observer(4);
    observer.add(capture);
    const auto hook = observer.hook();
    for (std::size_t position = 0; position < 3; ++position) {
        for (std::size_t layer = 0; layer < 4; ++layer) {
            const std::vector<float> v{static_cast<float>(layer), static_cast<float>(position)};
            hook(layer, position, v);
        }
    }
    EXPECT_EQ(capture->values(0).size(), 6U);
    EXPECT_EQ(capture->values(1)[0], 3.0F);
    EXPECT_EQ(capture->values(1)[5], 2.0F);
    observer.rollback(1);
    EXPECT_EQ(capture->values(0).size(), 2U);
}

}  // namespace
