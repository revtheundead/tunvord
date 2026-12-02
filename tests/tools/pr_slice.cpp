// The PR slice: runs a model over the token windows of a committed slice reference and checks two
// correctness bars against it (tunvord.reference.pr_slice writes the reference).
//
//     pr_slice MODEL.gguf SLICE.gguf [THREADS [ISA [LOGITS_HASH]]]
//
// Per position the reference holds Hugging Face's top 20 token ids and logits and the logsumexp.
// The bars: the engine's most likely token is Hugging Face's wherever Hugging Face's lead over
// its second token is at least 1e-3 (closer positions are near-ties, counted and reported), and
// every one of the 20 logits is within 0.05. The logsumexp difference is reported too. Prints a
// JSON summary; exits 1 if a bar fails.
//
// ISA is scalar, avx2, neon or auto (the default). Every logit's bits go into a hash (FNV-1a, 64
// bits), which is the same for every instruction set; with LOGITS_HASH given, another hash fails.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <vector>

#include "tunvord/gguf/gguf.hpp"
#include "tunvord/kernels/kernels.hpp"
#include "tunvord/kernels/thread_pool.hpp"
#include "tunvord/model/model.hpp"

namespace {

constexpr double kNearTie = 1e-3;
constexpr double kMaxLogitDiff = 0.05;

int fail(const std::string& message) {
    (void)std::fprintf(stderr, "pr_slice: %s\n", message.c_str());
    return 2;
}

std::vector<float> floats(const tunvord::gguf::File& file, const std::string& name) {
    const auto* t = file.tensor(name);
    if (t == nullptr || t->type != tunvord::gguf::TensorType::f32) {
        throw std::runtime_error("missing F32 tensor " + name);
    }
    std::vector<float> v(t->data.size() / sizeof(float));
    std::memcpy(v.data(), t->data.data(), t->data.size());
    return v;
}

int run(int argc, char** argv) {
    if (argc < 3 || argc > 6) {
        return fail("usage: pr_slice MODEL.gguf SLICE.gguf [THREADS [ISA [LOGITS_HASH]]]");
    }
    const std::size_t threads =
        argc >= 4 ? std::stoul(argv[3]) : std::max<std::size_t>(std::thread::hardware_concurrency(), 1);
    const std::string isa_arg = argc >= 5 ? argv[4] : "auto";
    if (isa_arg != "auto") {
        const auto isa = tunvord::kernels::isa_from_name(isa_arg);
        if (!isa || !tunvord::kernels::set_isa(*isa)) {
            return fail("this CPU doesn't have " + isa_arg);
        }
    }
    auto model_file = tunvord::gguf::File::open(argv[1]);
    auto slice = tunvord::gguf::File::open(argv[2]);
    if (!model_file || !slice) {
        return fail(!model_file ? model_file.error().message : slice.error().message);
    }
    auto sequences = slice->get_uint("slice.sequences");
    auto top = slice->get_uint("slice.top");
    if (!sequences || !top) {
        return fail("not a slice reference: slice.sequences or slice.top is missing");
    }

    std::vector<std::vector<std::int32_t>> tokens;
    std::size_t longest = 0;
    for (std::uint64_t s = 0; s < *sequences; ++s) {
        const auto ids = floats(*slice, "tokens." + std::to_string(s));
        tokens.emplace_back(ids.begin(), ids.end());
        longest = std::max(longest, ids.size());
    }
    auto model = tunvord::model::Model::load(*model_file, longest);
    if (!model) {
        return fail(model.error().message);
    }
    const std::size_t vocab = model->config().vocab;
    tunvord::kernels::ThreadPool pool(threads, true);
    tunvord::model::KvCache cache(model->kv_shape(),
                                  (longest + tunvord::model::kBlockTokens - 1) / tunvord::model::kBlockTokens,
                                  tunvord::model::KvType::f32);
    auto scratch = model->make_scratch(&pool);

    std::size_t positions = 0;
    std::size_t near_ties = 0;
    std::size_t near_tie_flips = 0;
    std::vector<std::string> misses;
    double max_diff = 0;
    double max_lse_diff = 0;
    std::string max_diff_at;
    std::uint64_t hash = 0xcbf29ce484222325U;
    for (std::uint64_t s = 0; s < *sequences; ++s) {
        const auto& seq = tokens[s];
        const auto top_ids = floats(*slice, "top_ids." + std::to_string(s));
        const auto top_logits = floats(*slice, "top_logits." + std::to_string(s));
        const auto lse = floats(*slice, "lse." + std::to_string(s));
        std::vector<float> logits(seq.size() * vocab);
        tunvord::model::Sequence sequence;
        if (auto ok = model->forward(cache, sequence, seq, logits, scratch); !ok) {
            return fail(ok.error().message);
        }
        tunvord::model::release(cache, sequence);
        for (const float logit : logits) {
            const auto bits = std::bit_cast<std::uint32_t>(logit);
            for (unsigned shift = 0; shift < 32; shift += 8) {
                hash = (hash ^ ((bits >> shift) & 0xFFU)) * 0x100000001b3U;
            }
        }
        for (std::size_t p = 0; p < seq.size(); ++p) {
            const float* have = logits.data() + p * vocab;
            const float* want_ids = top_ids.data() + p * *top;
            const float* want = top_logits.data() + p * *top;
            const auto engine_top = static_cast<std::size_t>(std::max_element(have, have + vocab) - have);
            const auto hf_top = static_cast<std::size_t>(want_ids[0]);
            const bool tie = static_cast<double>(want[0]) - static_cast<double>(want[1]) < kNearTie;
            if (tie) {
                ++near_ties;
                near_tie_flips += engine_top != hf_top ? 1 : 0;
            } else if (engine_top != hf_top) {
                misses.push_back("sequence " + std::to_string(s) + " position " + std::to_string(p));
            }
            for (std::uint64_t k = 0; k < *top; ++k) {
                const double d =
                    std::fabs(static_cast<double>(have[static_cast<std::size_t>(want_ids[k])]) - want[k]);
                if (d > max_diff) {
                    max_diff = d;
                    max_diff_at = "sequence " + std::to_string(s) + " position " + std::to_string(p);
                }
            }
            // The engine's logsumexp, in double.
            const float m = *std::max_element(have, have + vocab);
            double sum = 0;
            for (std::size_t v = 0; v < vocab; ++v) {
                sum += std::exp(static_cast<double>(have[v]) - m);
            }
            max_lse_diff = std::max(max_lse_diff, std::fabs(static_cast<double>(m) + std::log(sum) - lse[p]));
            ++positions;
        }
    }
    std::array<char, 17> hash_text{};
    (void)std::snprintf(hash_text.data(), hash_text.size(), "%016llx", static_cast<unsigned long long>(hash));
    const bool same_bits = argc < 6 || std::string(argv[5]) == hash_text.data();
    const bool passed = misses.empty() && max_diff <= kMaxLogitDiff && same_bits;
    (void)std::printf(
        "{\"passed\": %s, \"positions\": %zu, \"near_ties\": %zu, \"near_tie_flips\": %zu, \"top1_misses\": "
        "%zu, "
        "\"max_top20_logit_diff\": %.6g, \"max_diff_at\": \"%s\", \"max_logsumexp_diff\": %.6g, \"threads\": "
        "%zu, \"isa\": \"%s\", \"logits_hash\": \"%s\", \"same_bits\": %s}\n",
        passed ? "true" : "false", positions, near_ties, near_tie_flips, misses.size(), max_diff,
        max_diff_at.c_str(), max_lse_diff, threads,
        tunvord::kernels::isa_name(tunvord::kernels::active_isa()), hash_text.data(),
        same_bits ? "true" : "false");
    for (const auto& m : misses) {
        (void)std::fprintf(stderr, "top-1 miss at %s\n", m.c_str());
    }
    return passed ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        (void)std::fprintf(stderr, "pr_slice: %s\n", e.what());
        return 2;
    } catch (...) {
        return 2;
    }
}
