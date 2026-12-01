// Runs a model teacher-forced over token sequences and writes its logits and residuals, for the
// correctness check against Hugging Face (python -m tunvord.correctness).
//
//     teacher_forced MODEL.gguf TOKENS.gguf OUT.bin [f32|f16]
//
// TOKENS.gguf holds `reference.sequences` and one F32 tensor `tokens.<i>` per sequence. OUT.bin
// is raw little-endian float32: for each sequence in order, its logits [position][vocab], then
// each layer's residual after the layer [layer][position][hidden].
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "tunvord/gguf/gguf.hpp"
#include "tunvord/model/model.hpp"

namespace {

int fail(const std::string& message) {
    (void)std::fprintf(stderr, "teacher_forced: %s\n", message.c_str());
    return 1;
}

int run(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        return fail("usage: teacher_forced MODEL.gguf TOKENS.gguf OUT.bin [f32|f16]");
    }
    const std::vector<std::string> args(argv + 1, argv + argc);
    const auto kv =
        args.size() == 4 && args[3] == "f16" ? tunvord::model::KvType::f16 : tunvord::model::KvType::f32;

    auto file = tunvord::gguf::File::open(args[0]);
    auto tokens_file = tunvord::gguf::File::open(args[1]);
    if (!file || !tokens_file) {
        return fail(!file ? file.error().message : tokens_file.error().message);
    }
    auto sequences = tokens_file->get_uint("reference.sequences");
    if (!sequences) {
        return fail(sequences.error().message);
    }

    // Every sequence's token ids, read first so the RoPE table and cache can be sized to the longest.
    std::vector<std::vector<std::int32_t>> all;
    std::size_t longest = 0;
    for (std::uint64_t s = 0; s < *sequences; ++s) {
        const auto* t = tokens_file->tensor("tokens." + std::to_string(s));
        if (t == nullptr || t->type != tunvord::gguf::TensorType::f32) {
            return fail("missing F32 tensor tokens." + std::to_string(s));
        }
        std::vector<float> ids(t->data.size() / sizeof(float));
        std::memcpy(ids.data(), t->data.data(), t->data.size());
        all.emplace_back(ids.begin(), ids.end());
        longest = std::max(longest, ids.size());
    }

    auto model = tunvord::model::Model::load(*file, longest);
    if (!model) {
        return fail(model.error().message);
    }
    const auto& c = model->config();
    std::FILE* out = std::fopen(args[2].c_str(), "wb");
    if (out == nullptr) {
        return fail("cannot write " + args[2]);
    }
    const std::size_t blocks = (longest + tunvord::model::kBlockTokens - 1) / tunvord::model::kBlockTokens;
    tunvord::model::KvCache cache(model->kv_shape(), blocks, kv);
    auto scratch = model->make_scratch();
    for (const auto& tokens : all) {
        tunvord::model::Sequence sequence;
        std::vector<float> logits(tokens.size() * c.vocab);
        std::vector<float> residuals(c.layers * tokens.size() * c.hidden);
        auto hook = [&](std::size_t layer, std::size_t position, std::span<const float> x) {
            std::copy(x.begin(), x.end(),
                      residuals.begin() +
                          static_cast<std::ptrdiff_t>((layer * tokens.size() + position) * c.hidden));
        };
        auto ok = model->forward(cache, sequence, tokens, logits, scratch, hook);
        if (!ok) {
            (void)std::fclose(out);  // already failing; the first error is the one reported
            return fail(ok.error().message);
        }
        tunvord::model::release(cache, sequence);
        const bool written =
            std::fwrite(logits.data(), sizeof(float), logits.size(), out) == logits.size() &&
            std::fwrite(residuals.data(), sizeof(float), residuals.size(), out) == residuals.size();
        if (!written) {
            (void)std::fclose(out);  // already failing; the first error is the one reported
            return fail("write to " + args[2] + " failed");
        }
        (void)std::fprintf(stderr, "sequence of %zu tokens done\n", tokens.size());
    }
    return std::fclose(out) == 0 ? 0 : fail("closing " + args[2] + " failed");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        (void)std::fprintf(stderr, "teacher_forced: %s\n", e.what());
    } catch (...) {
        (void)std::fprintf(stderr, "teacher_forced: unknown error\n");
    }
    return 1;
}
