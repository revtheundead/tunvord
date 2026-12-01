#include "tunvord/runtime/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "tunvord/kernels/numerics.hpp"

namespace tunvord::runtime {

namespace {

std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// log-softmax of the raw logits at `token`, with the engine's exp, summed in id order.
struct LogSoftmax {
    float max = -std::numeric_limits<float>::infinity();
    double log_sum = 0;

    explicit LogSoftmax(std::span<const float> logits) {
        for (float v : logits) {
            max = std::max(max, v);
        }
        double sum = 0;
        for (float v : logits) {
            sum += kernels::exp_f32(v - max);
        }
        log_sum = std::log(sum);
    }
    [[nodiscard]] float at(float logit) const {
        return static_cast<float>(static_cast<double>(logit - max) - log_sum);
    }
};

}  // namespace

double uniform(std::uint64_t seed, std::uint64_t index) noexcept {
    const std::uint64_t bits = splitmix64(seed ^ splitmix64(index));
    return static_cast<double>(bits >> 11) * 0x1p-53;  // the top 53 bits, exactly representable
}

std::expected<void, Error> validate(const SamplingParams& p, std::size_t vocab) {
    auto fail = [](std::string message) { return std::unexpected(Error{std::move(message)}); };
    if (!(p.temperature >= 0.0F && p.temperature <= 2.0F)) {
        return fail("temperature must be between 0 and 2");
    }
    if (!(p.top_p > 0.0F && p.top_p <= 1.0F)) {
        return fail("top_p must be greater than 0 and at most 1");
    }
    if (!(p.min_p >= 0.0F && p.min_p <= 1.0F)) {
        return fail("min_p must be between 0 and 1");
    }
    if (p.top_k < 0) {
        return fail("top_k must not be negative");
    }
    if (!(p.repetition_penalty > 0.0F && p.repetition_penalty <= 10.0F)) {
        return fail("repetition_penalty must be greater than 0 and at most 10");
    }
    for (float penalty : {p.presence_penalty, p.frequency_penalty}) {
        if (!(penalty >= -2.0F && penalty <= 2.0F)) {
            return fail("presence_penalty and frequency_penalty must be between -2 and 2");
        }
    }
    for (const auto& [token, bias] : p.logit_bias) {
        if (token < 0 || static_cast<std::size_t>(token) >= vocab) {
            return fail("logit_bias names token " + std::to_string(token) +
                        ", which is outside the vocabulary");
        }
        if (!(bias >= -100.0F && bias <= 100.0F)) {
            return fail("logit_bias values must be between -100 and 100");
        }
    }
    return {};
}

Sampler::Sampler(std::size_t vocab) : work_(vocab), order_(vocab), counts_(vocab), probs_(vocab) {}

Sampled Sampler::sample(const SamplingParams& p, std::span<const float> logits,
                        std::span<const std::int32_t> prompt, std::span<const std::int32_t> output,
                        std::uint64_t index, std::size_t top_logprobs) {
    const std::size_t vocab = logits.size();
    work_.assign(logits.begin(), logits.end());
    order_.resize(vocab);
    probs_.resize(vocab);

    // 1. Bias and penalties.
    for (const auto& [token, bias] : p.logit_bias) {
        work_[static_cast<std::size_t>(token)] += bias;
    }
    if (p.repetition_penalty != 1.0F) {
        // Each token seen in the prompt or output is penalised once, as in CTRL and vLLM.
        counts_.assign(vocab, 0);
        for (auto seen : {prompt, output}) {
            for (std::int32_t t : seen) {
                counts_[static_cast<std::size_t>(t)] = 1;
            }
        }
        for (std::size_t t = 0; t < vocab; ++t) {
            if (counts_[t] != 0) {
                work_[t] = work_[t] > 0 ? work_[t] / p.repetition_penalty : work_[t] * p.repetition_penalty;
            }
        }
    }
    if (p.presence_penalty != 0.0F || p.frequency_penalty != 0.0F) {
        counts_.assign(vocab, 0);
        for (std::int32_t t : output) {
            ++counts_[static_cast<std::size_t>(t)];
        }
        for (std::size_t t = 0; t < vocab; ++t) {
            if (counts_[t] != 0) {
                work_[t] -= p.presence_penalty + p.frequency_penalty * static_cast<float>(counts_[t]);
            }
        }
    }

    // Tokens by adjusted logit, highest first, lower id first on ties.
    for (std::size_t t = 0; t < vocab; ++t) {
        order_[t] = static_cast<std::int32_t>(t);
    }
    auto before = [&](std::int32_t a, std::int32_t b) {
        const float x = work_[static_cast<std::size_t>(a)];
        const float y = work_[static_cast<std::size_t>(b)];
        return x != y ? x > y : a < b;
    };

    std::int32_t chosen = 0;
    if (p.temperature == 0.0F) {
        chosen = *std::ranges::min_element(order_, before);
    } else {
        // 2. top-k, top-p and min-p, on the distribution at temperature 1.
        std::size_t kept = vocab;
        if (p.top_k > 0 && static_cast<std::size_t>(p.top_k) < vocab) {
            kept = static_cast<std::size_t>(p.top_k);
            std::ranges::partial_sort(order_, order_.begin() + static_cast<std::ptrdiff_t>(kept), before);
        } else {
            std::ranges::sort(order_, before);
        }
        const float top = work_[static_cast<std::size_t>(order_[0])];
        double total = 0;
        for (std::size_t k = 0; k < kept; ++k) {
            probs_[k] = kernels::exp_f32(work_[static_cast<std::size_t>(order_[k])] - top);
            total += probs_[k];
        }
        if (p.top_p < 1.0F) {
            double cumulative = 0;
            std::size_t k = 0;
            while (k < kept) {
                cumulative += probs_[k++];
                if (cumulative >= static_cast<double>(p.top_p) * total) {
                    break;
                }
            }
            kept = k;
        }
        if (p.min_p > 0.0F) {
            // probs_[0] is the largest; keep tokens at least min_p times as likely.
            std::size_t k = 1;
            while (k < kept && probs_[k] >= static_cast<double>(p.min_p) * probs_[0]) {
                ++k;
            }
            kept = k;
        }
        // 3. Temperature over what is left, then the draw.
        total = 0;
        for (std::size_t k = 0; k < kept; ++k) {
            probs_[k] = kernels::exp_f32((work_[static_cast<std::size_t>(order_[k])] - top) / p.temperature);
            total += probs_[k];
        }
        const double target = uniform(p.seed, index) * total;
        double cumulative = 0;
        chosen = order_[kept - 1];
        for (std::size_t k = 0; k < kept; ++k) {
            cumulative += probs_[k];
            if (target < cumulative) {
                chosen = order_[k];
                break;
            }
        }
    }

    return describe(logits, chosen, top_logprobs);
}

Sampled Sampler::describe(std::span<const float> logits, std::int32_t token, std::size_t top_logprobs) {
    const std::size_t vocab = logits.size();
    order_.resize(vocab);
    Sampled result;
    result.token = token;
    const LogSoftmax raw(logits);
    result.logprob = raw.at(logits[static_cast<std::size_t>(token)]);
    if (top_logprobs > 0) {
        // The most likely tokens under the raw logits, not the adjusted ones.
        const std::size_t n = std::min(top_logprobs, vocab);
        for (std::size_t t = 0; t < vocab; ++t) {
            order_[t] = static_cast<std::int32_t>(t);
        }
        std::ranges::partial_sort(order_, order_.begin() + static_cast<std::ptrdiff_t>(n),
                                  [&](std::int32_t a, std::int32_t b) {
                                      const float x = logits[static_cast<std::size_t>(a)];
                                      const float y = logits[static_cast<std::size_t>(b)];
                                      return x != y ? x > y : a < b;
                                  });
        for (std::size_t k = 0; k < n; ++k) {
            result.top.push_back({order_[k], raw.at(logits[static_cast<std::size_t>(order_[k])])});
        }
    }
    return result;
}

}  // namespace tunvord::runtime
