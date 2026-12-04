#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "tunvord/monitor/policy.hpp"
#include "tunvord/server/api.hpp"

// The judge that escalate asks: any OpenAI-compatible /v1/chat/completions endpoint.
//
// It gets a fixed prompt and the request quoted as JSON data, and must answer with a JSON verdict.
// Everything else, a timeout, a connection error, another status or an answer that isn't a verdict,
// is a judge failure, which the monitor's policy turns into letting the request through or not.
namespace tunvord::server {

struct JudgeQuestion {
    Json content;  // the request's text that the operator didn't write
    std::string monitor;
    double score = 0;
    std::optional<double> threshold;
    std::string cause;  // the cause span's text
};

struct JudgeAnswer {
    std::optional<bool> block;  // none on a failure
    std::string reason;         // the judge's own words, which may quote the prompt
    std::string failure;        // what went wrong, without any of the judge's text
    std::int64_t ms = 0;
};

class Judge {
  public:
    Judge(monitor::JudgePolicy policy, std::string api_key);

    // Waits at most the policy's timeout, all told.
    [[nodiscard]] JudgeAnswer ask(const JudgeQuestion& question) const;

    // Names the prompt, its version and the verdict's schema.
    [[nodiscard]] static const std::string& prompt_sha256();

  private:
    monitor::JudgePolicy policy_;
    std::string api_key_;
};

// The verdict in the judge's answer, or what is wrong with it.
[[nodiscard]] JudgeAnswer parse_verdict(std::string_view body);

}  // namespace tunvord::server
