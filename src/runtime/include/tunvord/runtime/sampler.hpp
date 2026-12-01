#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

// Choosing the next token from the model's logits, in one fixed, documented chain:
//
//   1. logit_bias, then penalties: repetition over the prompt and output, presence and frequency
//      over the output only (as OpenAI defines them);
//   2. top-k, then top-p, then min-p, each computed on the distribution at temperature 1;
//   3. temperature, then a draw from what is left. Temperature 0 means the most likely token.
//
// The random number for a draw comes from the request's seed and the token's index alone, with
// no state carried between draws, so a request samples the same tokens whatever else runs in
// the same batch and however its steps are split. Probabilities use the engine's own exp, so
// they are the same on every platform.
namespace tunvord::runtime {

struct SamplingParams {
    float temperature = 1.0F;  // 0 is greedy
    std::int32_t top_k = 0;    // 0 keeps every token
    float top_p = 1.0F;        // 1 keeps every token
    float min_p = 0.0F;        // 0 keeps every token
    float repetition_penalty = 1.0F;
    float presence_penalty = 0.0F;
    float frequency_penalty = 0.0F;
    std::vector<std::pair<std::int32_t, float>> logit_bias;
    std::uint64_t seed = 0;
};

struct Error {
    std::string message;
};

// Checks the parameters against the ranges OpenAI documents (temperature 0 to 2, top_p in (0, 1],
// penalties -2 to 2, logit_bias -100 to 100) and token ids against the vocabulary.
[[nodiscard]] std::expected<void, Error> validate(const SamplingParams& params, std::size_t vocab);

struct TokenLogprob {
    std::int32_t token = 0;
    float logprob = 0;
};

struct Sampled {
    std::int32_t token = 0;
    float logprob = 0;              // under the model's own distribution: log-softmax of the raw logits
    std::vector<TokenLogprob> top;  // the `top_logprobs` most likely tokens, most likely first
};

// A uniform number in [0, 1) from (seed, index), by two rounds of SplitMix64's finaliser.
[[nodiscard]] double uniform(std::uint64_t seed, std::uint64_t index) noexcept;

class Sampler {
  public:
    explicit Sampler(std::size_t vocab);

    // The token at position `index` of the output. `prompt` and `output` are the tokens so far,
    // for the penalties. The sampler's buffers are reused, so once they have grown to the
    // vocabulary's size a call allocates only the returned `top` list, when top_logprobs > 0.
    [[nodiscard]] Sampled sample(const SamplingParams& params, std::span<const float> logits,
                                 std::span<const std::int32_t> prompt, std::span<const std::int32_t> output,
                                 std::uint64_t index, std::size_t top_logprobs);
    // The logprob and top list for a token chosen some other way, such as the `</think>` the
    // engine inserts when a thinking budget runs out.
    [[nodiscard]] Sampled describe(std::span<const float> logits, std::int32_t token,
                                   std::size_t top_logprobs);

  private:
    std::vector<float> work_;
    std::vector<std::int32_t> order_;
    std::vector<std::uint32_t> counts_;
    std::vector<double> probs_;
};

}  // namespace tunvord::runtime
