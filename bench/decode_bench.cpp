// Whole-model speed: a prompt, then greedy decoding, on the engine's own forward pass.
//
//     decode_bench MODEL.gguf [THREADS [ISA [PROMPT [NEW]]]]
//
// Runs PROMPT tokens (default 64) and decodes NEW more (default 64), with the F16 KV cache and the
// waiting threads spinning, as tunvord serve does. The token ids are fixed, and every ISA gives the
// same reply. The first run warms the page cache and isn't counted; three more are, and the JSON
// line gives the median of each. ISA is scalar, avx2, neon or auto (the default).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <thread>
#include <vector>

#include "tunvord/gguf/gguf.hpp"
#include "tunvord/kernels/kernels.hpp"
#include "tunvord/kernels/thread_pool.hpp"
#include "tunvord/model/model.hpp"

namespace {

using Clock = std::chrono::steady_clock;

int fail(const std::string& message) {
    (void)std::fprintf(stderr, "decode_bench: %s\n", message.c_str());
    return 2;
}

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int run(const std::vector<std::string>& args) {
    if (args.empty() || args.size() > 5) {
        return fail("usage: decode_bench MODEL.gguf [THREADS [ISA [PROMPT [NEW]]]]");
    }
    const std::size_t threads = args.size() >= 2
                                    ? std::stoul(args[1])
                                    : std::max<std::size_t>(std::thread::hardware_concurrency(), 1);
    if (args.size() >= 3 && args[2] != "auto") {
        const auto isa = tunvord::kernels::isa_from_name(args[2]);
        if (!isa || !tunvord::kernels::set_isa(*isa)) {
            return fail("this CPU doesn't have " + args[2]);
        }
    }
    const std::size_t prompt = args.size() >= 4 ? std::stoul(args[3]) : 64;
    const std::size_t count = args.size() >= 5 ? std::stoul(args[4]) : 64;
    if (prompt == 0 || count == 0) {
        return fail("PROMPT and NEW must be at least 1");
    }
    auto file = tunvord::gguf::File::open(args[0]);
    if (!file) {
        return fail(file.error().message);
    }
    auto model = tunvord::model::Model::load(*file, prompt + count);
    if (!model) {
        return fail(model.error().message);
    }
    tunvord::kernels::ThreadPool pool(threads, true);
    const std::size_t blocks = (prompt + count) / tunvord::model::kBlockTokens + 1;
    tunvord::model::KvCache cache(model->kv_shape(), blocks, tunvord::model::KvType::f16);
    auto scratch = model->make_scratch(&pool);
    std::vector<std::int32_t> ids(prompt);
    for (std::size_t i = 0; i < prompt; ++i) {
        ids[i] = static_cast<std::int32_t>((i * 37 + 1000) % model->config().vocab);
    }
    std::vector<float> logits(model->config().vocab);
    std::array<double, 3> prompt_ms{};
    std::array<double, 3> decode_ms{};
    std::int32_t last = 0;
    for (std::size_t round = 0; round <= prompt_ms.size(); ++round) {
        tunvord::model::Sequence sequence;
        auto start = Clock::now();
        if (auto ok = model->forward(cache, sequence, ids, logits, scratch); !ok) {
            return fail(ok.error().message);
        }
        const double prompt_time = ms_since(start);
        start = Clock::now();
        for (std::size_t i = 0; i < count; ++i) {
            last = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            if (auto ok = model->forward(cache, sequence, std::array{last}, logits, scratch); !ok) {
                return fail(ok.error().message);
            }
        }
        const double decode_time = ms_since(start);
        tunvord::model::release(cache, sequence);
        if (round > 0) {
            prompt_ms[round - 1] = prompt_time / static_cast<double>(prompt);
            decode_ms[round - 1] = decode_time / static_cast<double>(count);
        }
    }
    std::ranges::sort(prompt_ms);
    std::ranges::sort(decode_ms);
    (void)std::printf(
        "{\"isa\": \"%s\", \"threads\": %zu, \"prompt_tokens\": %zu, \"new_tokens\": %zu, "
        "\"prompt_ms_per_token\": %.2f, \"decode_ms_per_token\": %.2f, \"decode_tokens_per_s\": %.2f, "
        "\"last_token\": %d}\n",
        tunvord::kernels::isa_name(tunvord::kernels::active_isa()), threads, prompt, count, prompt_ms[1],
        decode_ms[1], 1000.0 / decode_ms[1], last);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(std::vector<std::string>(argv + 1, argv + argc));
    } catch (const std::exception& e) {
        (void)std::fprintf(stderr, "decode_bench: %s\n", e.what());
        return 2;
    } catch (...) {
        return 2;
    }
}
