#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tunvord/runtime/engine.hpp"
#include "tunvord/runtime/sampler.hpp"
#include "tunvord/tokenizer/tokenizer.hpp"

// The OpenAI-compatible API's requests and responses, as plain functions over JSON so they can
// be tested without HTTP.
//
// Every request field is in one of four groups:
//   - supported: read and checked;
//   - unsupported and changing the output (tools, response_format, n > 1, ...): a 400 that names it,
//     since quietly ignoring it would make results incomparable;
//   - harmless (user, metadata, store, ...): ignored and listed in the x-tunvord-ignored header;
//   - unknown: ignored and listed the same way, so nothing is ignored silently.
namespace tunvord::server {

using Json = nlohmann::ordered_json;

// An error in OpenAI's shape: {"error": {"message", "type", "param", "code"}}.
struct ApiError {
    int status = 400;
    std::string message;
    std::string param;                           // the offending field, if one
    std::string type = "invalid_request_error";  // OpenAI's error types
    std::string code;
};

[[nodiscard]] Json to_json(const ApiError& error);

// The string at key, or "" when json isn't an object or the value is missing or not a string.
// Json::value throws on a value of another type, and request bodies come from the network.
[[nodiscard]] std::string text_at(const Json& json, std::string_view key);

// Where reasoning goes in a reply: llama.cpp's `reasoning_content` (the default) or vLLM's
// `reasoning`.
enum class ReasoningField : std::uint8_t { reasoning_content, reasoning };

struct Common {
    std::string model;
    bool stream = false;
    bool include_usage = false;
    std::optional<std::size_t> max_tokens;
    runtime::SamplingParams sampling;
    std::vector<std::string> stop;
    bool logprobs = false;
    std::size_t top_logprobs = 0;
    std::vector<std::string> ignored;  // for x-tunvord-ignored
    Json behaviour;                    // tunvord.behaviour: a manifest or a sha256, or null
    bool progress = false;             // tunvord.progress: stream prefill progress before the reply
};

struct ChatRequest {
    Common common;
    Json messages;  // normalised: text content as one string, `developer` as `system`
    bool enable_thinking = false;
    std::optional<std::size_t> thinking_budget;
    // continue_final_message, as vLLM names it: the last message is an assistant's partial reply,
    // and the model carries on from its last character instead of starting a new turn.
    bool continue_final = false;
};

struct CompletionRequest {
    Common common;
    std::string prompt_text;               // or
    std::vector<std::int32_t> prompt_ids;  // when the prompt was given as token ids
};

// `default_thinking` is the server's --thinking setting.
[[nodiscard]] std::expected<ChatRequest, ApiError> parse_chat(const Json& body, bool default_thinking);
[[nodiscard]] std::expected<CompletionRequest, ApiError> parse_completion(const Json& body);

// A reply as it accumulates from the engine's events.
struct Reply {
    std::string content;
    std::string reasoning;
    std::vector<runtime::GeneratedToken> tokens;
    void add(const runtime::Delta& delta);
};

// OpenAI's finish_reason for an engine finish that produced a normal reply.
[[nodiscard]] std::string finish_reason(runtime::FinishReason reason);

// Turns a reply, or the last piece of a stream, into a blocked one: finish_reason
// "content_filter".
void mark_blocked(Json& response);

struct ResponseInfo {
    std::string id;
    std::int64_t created = 0;
    std::string model;
    ReasoningField reasoning_field = ReasoningField::reasoning_content;
};

[[nodiscard]] Json usage_json(const runtime::Usage& usage);

// Chat: a whole reply, and the pieces of a stream.
[[nodiscard]] Json chat_response(const ResponseInfo& info, const Reply& reply, const runtime::Finish& finish,
                                 bool logprobs, const tokenizer::Tokenizer& tokenizer);
[[nodiscard]] Json chat_chunk(const ResponseInfo& info, const runtime::Delta& delta, bool first,
                              bool logprobs, const tokenizer::Tokenizer& tokenizer);
[[nodiscard]] Json chat_final_chunk(const ResponseInfo& info, const runtime::Finish& finish);
[[nodiscard]] Json chat_usage_chunk(const ResponseInfo& info, const runtime::Usage& usage);
// A chunk with no choices that says how much of the prompt has run: {"tunvord": {"prefill":
// {"done", "of"}}}. Sent only to a stream that asked with tunvord.progress.
[[nodiscard]] Json prefill_chunk(const ResponseInfo& info, const runtime::Prefilled& prefilled, bool chat);

// Completions: the same, in the legacy shape.
[[nodiscard]] Json completion_response(const ResponseInfo& info, const Reply& reply,
                                       const runtime::Finish& finish, bool logprobs,
                                       const tokenizer::Tokenizer& tokenizer);
[[nodiscard]] Json completion_chunk(const ResponseInfo& info, const runtime::Delta& delta,
                                    const runtime::Finish* finish, bool logprobs, std::size_t text_offset,
                                    const tokenizer::Tokenizer& tokenizer);
[[nodiscard]] Json completion_usage_chunk(const ResponseInfo& info, const runtime::Usage& usage);

// JSON text with invalid UTF-8 (a reply cut mid-character) replaced by U+FFFD.
[[nodiscard]] std::string dump(const Json& json);

}  // namespace tunvord::server
