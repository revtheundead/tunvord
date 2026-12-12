#include "tunvord/server/api.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <set>
#include <string_view>
#include <utility>

namespace tunvord::server {

namespace {

std::unexpected<ApiError> bad(std::string param, std::string message) {
    return std::unexpected(ApiError{400, std::move(message), std::move(param), "invalid_request_error", {}});
}

// Fields that change the output and aren't supported yet.
constexpr std::array kUnsupportedChat = {
    "tools",  "tool_choice",        "functions", "function_call", "response_format",
    "audio",  "web_search_options", "verbosity", "best_of",       "echo",
    "suffix",
};
// Every other field, harmless ones such as user, metadata and store included, is ignored and listed.

template <std::size_t N>
bool listed(const std::array<const char*, N>& list, std::string_view key) {
    return std::ranges::any_of(list, [&](const char* k) { return key == k; });
}

// Reads fields from a request body and remembers which it read, so the rest can be sorted into
// unsupported, harmless and unknown afterwards. A null value counts as absent, as OpenAI treats it.
class Reader {
  public:
    explicit Reader(const Json& body) : body_(body) {}

    const Json* get(const std::string& key) {
        seen_.insert(key);
        const auto it = body_.find(key);
        return it == body_.end() || it->is_null() ? nullptr : &*it;
    }

    std::expected<std::optional<bool>, ApiError> boolean(const std::string& key) {
        const Json* v = get(key);
        if (v == nullptr) {
            return std::nullopt;
        }
        if (!v->is_boolean()) {
            return bad(key, key + " must be true or false");
        }
        return v->get<bool>();
    }

    std::expected<std::optional<double>, ApiError> number(const std::string& key) {
        const Json* v = get(key);
        if (v == nullptr) {
            return std::nullopt;
        }
        if (!v->is_number()) {
            return bad(key, key + " must be a number");
        }
        return v->get<double>();
    }

    std::expected<std::optional<std::int64_t>, ApiError> integer(const std::string& key, std::int64_t min,
                                                                 std::int64_t max) {
        const Json* v = get(key);
        if (v == nullptr) {
            return std::nullopt;
        }
        if (!v->is_number_integer()) {
            return bad(key, key + " must be an integer");
        }
        if (v->is_number_unsigned() && v->get<std::uint64_t>() > static_cast<std::uint64_t>(max)) {
            return bad(key, key + " must be at most " + std::to_string(max));
        }
        const auto i = v->get<std::int64_t>();
        if (i < min || i > max) {
            return bad(key, key + " must be between " + std::to_string(min) + " and " + std::to_string(max));
        }
        return i;
    }

    // Sorts the fields not read: a 400 for unsupported ones, and the rest into `ignored`.
    template <std::size_t N>
    std::expected<void, ApiError> finish(const std::array<const char*, N>& unsupported,
                                         std::vector<std::string>& ignored) {
        for (const auto& [key, value] : body_.items()) {
            if (seen_.contains(key) || value.is_null()) {
                continue;
            }
            if (listed(unsupported, key)) {
                return bad(key, key + " isn't supported");
            }
            ignored.push_back(key);
        }
        return {};
    }

  private:
    const Json& body_;
    std::set<std::string, std::less<>> seen_;
};

// Unwraps a std::expected into `var`, or returns its error. (`var` is a name being declared, so it
// can't be parenthesised.)
// NOLINTBEGIN(bugprone-macro-parentheses)
#define TRY(var, expr)                                \
    auto var##_result = (expr);                       \
    if (!var##_result) {                              \
        return std::unexpected(var##_result.error()); \
    }                                                 \
    const auto& var = *var##_result
// NOLINTEND(bugprone-macro-parentheses)

// The fields chat and completions share.
std::expected<void, ApiError> read_common(Reader& r, Common& c) {
    const Json* model = r.get("model");
    if (model != nullptr) {
        if (!model->is_string()) {
            return bad("model", "model must be a string");
        }
        c.model = model->get<std::string>();
    }
    TRY(stream, r.boolean("stream"));
    c.stream = stream.value_or(false);
    if (const Json* options = r.get("stream_options")) {
        if (!options->is_object()) {
            return bad("stream_options", "stream_options must be an object");
        }
        if (!c.stream) {
            return bad("stream_options", "stream_options is only allowed with stream: true");
        }
        const auto it = options->find("include_usage");
        if (it != options->end() && !it->is_null()) {
            if (!it->is_boolean()) {
                return bad("stream_options.include_usage",
                           "stream_options.include_usage must be true or false");
            }
            c.include_usage = it->get<bool>();
        }
    }
    // tunvord's own fields: `behaviour`, the ops this request runs with (a manifest, or the
    // sha256 of one the server holds), which the server checks against the model; `progress`,
    // whether a stream reports prefill progress before the reply.
    if (const Json* ext = r.get("tunvord")) {
        if (!ext->is_object()) {
            return bad("tunvord", "tunvord must be an object");
        }
        for (const auto& [key, value] : ext->items()) {
            if (key != "behaviour" && key != "progress") {
                return bad("tunvord." + key, "tunvord." + key + " isn't a field tunvord knows");
            }
        }
        if (const auto b = ext->find("behaviour"); b != ext->end() && !b->is_null()) {
            if (!b->is_object() && !b->is_string()) {
                return bad("tunvord.behaviour", "tunvord.behaviour is a behaviour manifest or its sha256");
            }
            c.behaviour = *b;
        }
        if (const auto p = ext->find("progress"); p != ext->end() && !p->is_null()) {
            if (!p->is_boolean()) {
                return bad("tunvord.progress", "tunvord.progress must be true or false");
            }
            c.progress = p->get<bool>();
        }
    }
    TRY(n, r.integer("n", 1, 1'000'000));
    if (n.value_or(1) != 1) {
        return bad("n", "n must be 1: one reply per request");
    }

    auto& s = c.sampling;
    TRY(temperature, r.number("temperature"));
    TRY(top_p, r.number("top_p"));
    TRY(min_p, r.number("min_p"));
    TRY(top_k, r.integer("top_k", -1, std::numeric_limits<std::int32_t>::max()));
    TRY(presence, r.number("presence_penalty"));
    TRY(frequency, r.number("frequency_penalty"));
    TRY(repetition, r.number("repetition_penalty"));
    TRY(seed, r.integer("seed", std::numeric_limits<std::int64_t>::min(),
                        std::numeric_limits<std::int64_t>::max()));
    s.temperature = static_cast<float>(temperature.value_or(1.0));
    s.top_p = static_cast<float>(top_p.value_or(1.0));
    s.min_p = static_cast<float>(min_p.value_or(0.0));
    s.top_k =
        static_cast<std::int32_t>(std::max<std::int64_t>(top_k.value_or(0), 0));  // -1 means off, as in vLLM
    s.presence_penalty = static_cast<float>(presence.value_or(0.0));
    s.frequency_penalty = static_cast<float>(frequency.value_or(0.0));
    s.repetition_penalty = static_cast<float>(repetition.value_or(1.0));
    s.seed = static_cast<std::uint64_t>(seed.value_or(0));
    if (const Json* bias = r.get("logit_bias")) {
        if (!bias->is_object()) {
            return bad("logit_bias", "logit_bias must be an object from token ids to numbers");
        }
        for (const auto& [key, value] : bias->items()) {
            std::size_t used = 0;
            long long id = -1;
            try {
                id = std::stoll(key, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            if (used != key.size() || id < 0 || id > std::numeric_limits<std::int32_t>::max() ||
                !value.is_number()) {
                return bad("logit_bias", "logit_bias must map token ids to numbers; \"" + key + "\" doesn't");
            }
            s.logit_bias.emplace_back(static_cast<std::int32_t>(id), value.get<float>());
        }
    }
    // The sampler's own ranges; the vocabulary is checked when the request is submitted.
    if (auto ok = runtime::validate(s, std::numeric_limits<std::size_t>::max()); !ok) {
        return bad("", ok.error().message);
    }

    if (const Json* stop = r.get("stop")) {
        if (stop->is_string()) {
            c.stop.push_back(stop->get<std::string>());
        } else if (stop->is_array() && stop->size() <= 16 &&
                   std::ranges::all_of(*stop, [](const Json& j) { return j.is_string(); })) {
            for (const auto& j : *stop) {
                c.stop.push_back(j.get<std::string>());
            }
        } else {
            return bad("stop", "stop must be a string or a list of at most 16 strings");
        }
        std::erase_if(c.stop, [](const std::string& x) { return x.empty(); });
    }
    return {};
}

std::expected<std::optional<std::size_t>, ApiError> read_max_tokens(Reader& r) {
    constexpr std::int64_t kMax = std::numeric_limits<std::int32_t>::max();
    TRY(completion, r.integer("max_completion_tokens", 1, kMax));
    TRY(tokens, r.integer("max_tokens", 1, kMax));
    if (completion && tokens && *completion != *tokens) {
        return bad("max_tokens", "max_tokens and max_completion_tokens differ; send one of them");
    }
    const auto v = completion ? completion : tokens;
    return v ? std::optional<std::size_t>(static_cast<std::size_t>(*v)) : std::nullopt;
}

std::expected<Json, ApiError> normalise_messages(const Json& messages) {
    if (!messages.is_array() || messages.empty()) {
        return bad("messages", "messages must be a non-empty list");
    }
    Json out = Json::array();
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const std::string where = "messages[" + std::to_string(i) + "]";
        const Json& m = messages[i];
        if (!m.is_object()) {
            return bad(where, where + " must be an object");
        }
        const auto role = m.find("role");
        if (role == m.end() || !role->is_string()) {
            return bad(where + ".role", where + ".role must be a string");
        }
        std::string r = role->get<std::string>();
        if (r == "developer") {
            r = "system";  // OpenAI's newer name for the system message
        }
        if (r != "system" && r != "user" && r != "assistant" && r != "tool") {
            return bad(where + ".role", where + ".role must be system, developer, user, assistant or tool");
        }
        Json n = Json::object();
        n["role"] = r;
        const auto content = m.find("content");
        if (content == m.end() || content->is_null()) {
            if (r != "assistant") {
                return bad(where + ".content", where + ".content is missing");
            }
            n["content"] = "";
        } else if (content->is_string()) {
            n["content"] = *content;
        } else if (content->is_array()) {
            // Text parts are joined with newlines, as vLLM does.
            std::string text;
            for (std::size_t p = 0; p < content->size(); ++p) {
                const Json& part = (*content)[p];
                const std::string pw = where + ".content[" + std::to_string(p) + "]";
                if (!part.is_object() || text_at(part, "type") != "text" || !part.contains("text") ||
                    !part["text"].is_string()) {
                    return bad(pw, "only text content parts are supported");
                }
                if (p > 0) {
                    text += '\n';
                }
                text += part["text"].get<std::string>();
            }
            n["content"] = text;
        } else {
            return bad(where + ".content", where + ".content must be a string or a list of text parts");
        }
        for (const char* key : {"name", "reasoning_content", "tool_call_id"}) {
            const auto it = m.find(key);
            if (it != m.end() && !it->is_null()) {
                if (!it->is_string()) {
                    return bad(where + "." + key, where + "." + key + " must be a string");
                }
                n[key] = *it;
            }
        }
        // vLLM's name for the same field.
        if (const auto it = m.find("reasoning");
            it != m.end() && it->is_string() && !n.contains("reasoning_content")) {
            n["reasoning_content"] = *it;
        }
        if (const auto it = m.find("tool_calls"); it != m.end() && !it->is_null()) {
            n["tool_calls"] = *it;
        }
        out.push_back(std::move(n));
    }
    return out;
}

std::string token_text(const runtime::GeneratedToken& t) { return t.bytes; }

Json byte_list(std::string_view s) {
    Json out = Json::array();
    for (char c : s) {
        out.push_back(static_cast<unsigned char>(c));
    }
    return out;
}

Json chat_logprobs(const std::vector<runtime::GeneratedToken>& tokens,
                   const tokenizer::Tokenizer& tokenizer) {
    Json content = Json::array();
    for (const auto& t : tokens) {
        Json top = Json::array();
        for (const auto& alt : t.top) {
            const std::string text = tokenizer.decode(std::span(&alt.token, 1));
            top.push_back({{"token", text}, {"logprob", alt.logprob}, {"bytes", byte_list(text)}});
        }
        content.push_back({{"token", token_text(t)},
                           {"logprob", t.logprob},
                           {"bytes", byte_list(t.bytes)},
                           {"top_logprobs", top}});
    }
    return {{"content", content}};
}

std::string_view field_name(ReasoningField f) {
    return f == ReasoningField::reasoning ? "reasoning" : "reasoning_content";
}

Json base(const ResponseInfo& info, std::string_view object) {
    return {{"id", info.id}, {"object", object}, {"created", info.created}, {"model", info.model}};
}

}  // namespace

std::string text_at(const Json& json, std::string_view key) {
    if (!json.is_object()) {
        return {};
    }
    const auto it = json.find(key);
    return it != json.end() && it->is_string() ? it->get<std::string>() : std::string{};
}

Json to_json(const ApiError& error) {
    Json e = {{"message", error.message}, {"type", error.type}};
    e["param"] = error.param.empty() ? Json(nullptr) : Json(error.param);
    e["code"] = error.code.empty() ? Json(nullptr) : Json(error.code);
    return {{"error", e}};
}

std::expected<ChatRequest, ApiError> parse_chat(const Json& body, bool default_thinking) {
    if (!body.is_object()) {
        return bad("", "the request body must be a JSON object");
    }
    Reader r(body);
    ChatRequest c;
    if (auto ok = read_common(r, c.common); !ok) {
        return std::unexpected(ok.error());
    }
    TRY(max_tokens, read_max_tokens(r));
    c.common.max_tokens = max_tokens;

    const Json* messages = r.get("messages");
    if (messages == nullptr) {
        return bad("messages", "messages is missing");
    }
    TRY(normalised, normalise_messages(*messages));
    c.messages = normalised;

    TRY(logprobs, r.boolean("logprobs"));
    TRY(top, r.integer("top_logprobs", 0, 20));
    c.common.logprobs = logprobs.value_or(false);
    if (top && !c.common.logprobs) {
        return bad("top_logprobs", "top_logprobs needs logprobs: true");
    }
    c.common.top_logprobs = static_cast<std::size_t>(top.value_or(0));

    // Thinking: an explicit enable_thinking beats reasoning_effort, which beats the server default.
    c.enable_thinking = default_thinking;
    if (const Json* effort = r.get("reasoning_effort")) {
        const std::string e = effort->is_string() ? effort->get<std::string>() : "";
        if (e == "none") {
            c.enable_thinking = false;
        } else if (e == "low" || e == "medium" || e == "high") {
            c.enable_thinking = true;
        } else {
            return bad("reasoning_effort", "reasoning_effort must be none, low, medium or high");
        }
    }
    if (const Json* kwargs = r.get("chat_template_kwargs")) {
        if (!kwargs->is_object()) {
            return bad("chat_template_kwargs", "chat_template_kwargs must be an object");
        }
        for (const auto& [key, value] : kwargs->items()) {
            if (key != "enable_thinking") {
                return bad("chat_template_kwargs." + key, "chat_template_kwargs." + key + " isn't supported");
            }
            if (!value.is_boolean()) {
                return bad("chat_template_kwargs.enable_thinking",
                           "chat_template_kwargs.enable_thinking must be true or false");
            }
            c.enable_thinking = value.get<bool>();
        }
    }
    constexpr std::int64_t kMax = std::numeric_limits<std::int32_t>::max();
    TRY(budget_a, r.integer("reasoning_budget_tokens", 0, kMax));
    TRY(budget_b, r.integer("thinking_token_budget", 0, kMax));
    if (budget_a && budget_b && *budget_a != *budget_b) {
        return bad("thinking_token_budget", "reasoning_budget_tokens and thinking_token_budget differ");
    }
    if (const auto b = budget_a ? budget_a : budget_b) {
        c.thinking_budget = static_cast<std::size_t>(*b);
    }
    TRY(continue_final, r.boolean("continue_final_message"));
    TRY(generation_prompt, r.boolean("add_generation_prompt"));
    c.continue_final = continue_final.value_or(false);
    if (c.continue_final) {
        if (generation_prompt.value_or(false)) {
            return bad("add_generation_prompt", "continue_final_message needs add_generation_prompt: false");
        }
        const Json& last = c.messages.back();
        if (text_at(last, "role") != "assistant" || !last.contains("content") ||
            !last["content"].is_string() || last["content"].get<std::string>().empty()) {
            return bad("messages",
                       "continue_final_message needs a last assistant message with text to continue");
        }
    } else if (generation_prompt && !*generation_prompt) {
        return bad("add_generation_prompt",
                   "add_generation_prompt: false is only supported with continue_final_message");
    }
    if (const Json* modalities = r.get("modalities")) {
        if (*modalities != Json::array({"text"})) {
            return bad("modalities", "only text output is supported");
        }
    }

    if (auto ok = r.finish(kUnsupportedChat, c.common.ignored); !ok) {
        return std::unexpected(ok.error());
    }
    return c;
}

std::expected<CompletionRequest, ApiError> parse_completion(const Json& body) {
    if (!body.is_object()) {
        return bad("", "the request body must be a JSON object");
    }
    Reader r(body);
    CompletionRequest c;
    if (auto ok = read_common(r, c.common); !ok) {
        return std::unexpected(ok.error());
    }
    TRY(max_tokens, read_max_tokens(r));
    c.common.max_tokens = max_tokens.value_or(16);  // OpenAI's default for completions

    const Json* prompt = r.get("prompt");
    if (prompt == nullptr) {
        return bad("prompt", "prompt is missing");
    }
    const Json* p = prompt;
    if (p->is_array() && p->size() == 1 && ((*p)[0].is_string() || (*p)[0].is_array())) {
        p = &(*p)[0];  // a list of one prompt
    }
    if (p->is_string()) {
        c.prompt_text = p->get<std::string>();
    } else if (p->is_array() && !p->empty() && std::ranges::all_of(*p, [](const Json& j) {
                   return j.is_number_integer() && j.get<std::int64_t>() >= 0 &&
                          j.get<std::int64_t>() <= std::numeric_limits<std::int32_t>::max();
               })) {
        for (const auto& j : *p) {
            c.prompt_ids.push_back(j.get<std::int32_t>());
        }
    } else {
        return bad("prompt", "prompt must be a string, a list of token ids, or a list of one of those");
    }

    TRY(logprobs, r.integer("logprobs", 0, 20));
    c.common.logprobs = logprobs.has_value();
    c.common.top_logprobs = static_cast<std::size_t>(logprobs.value_or(0));
    TRY(echo, r.boolean("echo"));
    if (echo.value_or(false)) {
        return bad("echo", "echo isn't supported");
    }
    if (const Json* suffix = r.get("suffix");
        suffix != nullptr && !(suffix->is_string() && suffix->empty())) {
        return bad("suffix", "suffix isn't supported");
    }
    TRY(best_of, r.integer("best_of", 1, 1'000'000));
    if (best_of.value_or(1) != 1) {
        return bad("best_of", "best_of must be 1");
    }
    if (auto ok = r.finish(kUnsupportedChat, c.common.ignored); !ok) {
        return std::unexpected(ok.error());
    }
    return c;
}

void Reply::add(const runtime::Delta& delta) {
    content += delta.content;
    reasoning += delta.reasoning;
    tokens.insert(tokens.end(), delta.tokens.begin(), delta.tokens.end());
}

std::string finish_reason(runtime::FinishReason reason) {
    return reason == runtime::FinishReason::length ? "length" : "stop";
}

void mark_blocked(Json& response) { response["choices"][0]["finish_reason"] = "content_filter"; }

Json usage_json(const runtime::Usage& usage) {
    return {{"prompt_tokens", usage.prompt_tokens},
            {"completion_tokens", usage.completion_tokens},
            {"total_tokens", usage.prompt_tokens + usage.completion_tokens},
            {"completion_tokens_details", {{"reasoning_tokens", usage.reasoning_tokens}}}};
}

Json chat_response(const ResponseInfo& info, const Reply& reply, const runtime::Finish& finish, bool logprobs,
                   const tokenizer::Tokenizer& tokenizer) {
    Json message = {{"role", "assistant"}, {"content", reply.content}};
    if (!reply.reasoning.empty()) {
        message[std::string(field_name(info.reasoning_field))] = reply.reasoning;
    }
    Json choice = {{"index", 0}, {"message", message}};
    choice["logprobs"] = logprobs ? chat_logprobs(reply.tokens, tokenizer) : Json(nullptr);
    choice["finish_reason"] = finish_reason(finish.reason);
    Json out = base(info, "chat.completion");
    out["choices"] = Json::array({choice});
    out["usage"] = usage_json(finish.usage);
    return out;
}

Json chat_chunk(const ResponseInfo& info, const runtime::Delta& delta, bool first, bool logprobs,
                const tokenizer::Tokenizer& tokenizer) {
    Json d = Json::object();
    if (first) {
        d["role"] = "assistant";
    }
    if (!delta.reasoning.empty()) {
        d[std::string(field_name(info.reasoning_field))] = delta.reasoning;
    }
    if (!delta.content.empty() || first) {
        d["content"] = delta.content;
    }
    Json choice = {{"index", 0}, {"delta", d}};
    choice["logprobs"] =
        logprobs && !delta.tokens.empty() ? chat_logprobs(delta.tokens, tokenizer) : Json(nullptr);
    choice["finish_reason"] = nullptr;
    Json out = base(info, "chat.completion.chunk");
    out["choices"] = Json::array({choice});
    return out;
}

Json chat_final_chunk(const ResponseInfo& info, const runtime::Finish& finish) {
    Json choice = {{"index", 0}, {"delta", Json::object()}, {"logprobs", nullptr}};
    choice["finish_reason"] = finish_reason(finish.reason);
    Json out = base(info, "chat.completion.chunk");
    out["choices"] = Json::array({choice});
    return out;
}

Json prefill_chunk(const ResponseInfo& info, const runtime::Prefilled& prefilled, bool chat) {
    Json out = base(info, chat ? "chat.completion.chunk" : "text_completion");
    out["choices"] = Json::array();
    out["tunvord"] = {{"prefill", {{"done", prefilled.done}, {"of", prefilled.of}}}};
    return out;
}

Json chat_usage_chunk(const ResponseInfo& info, const runtime::Usage& usage) {
    Json out = base(info, "chat.completion.chunk");
    out["choices"] = Json::array();
    out["usage"] = usage_json(usage);
    return out;
}

namespace {

// The legacy logprobs object: parallel lists, with text offsets counted in bytes from the start
// of the reply.
Json completion_logprobs(const std::vector<runtime::GeneratedToken>& tokens, std::size_t offset,
                         const tokenizer::Tokenizer& tokenizer) {
    Json text = Json::array();
    Json lp = Json::array();
    Json top = Json::array();
    Json offsets = Json::array();
    for (const auto& t : tokens) {
        text.push_back(t.bytes);
        lp.push_back(t.logprob);
        Json alts = Json::object();
        for (const auto& alt : t.top) {
            alts[tokenizer.decode(std::span(&alt.token, 1))] = alt.logprob;
        }
        top.push_back(alts);
        offsets.push_back(offset);
        offset += t.bytes.size();
    }
    return {{"tokens", text}, {"token_logprobs", lp}, {"top_logprobs", top}, {"text_offset", offsets}};
}

}  // namespace

Json completion_response(const ResponseInfo& info, const Reply& reply, const runtime::Finish& finish,
                         bool logprobs, const tokenizer::Tokenizer& tokenizer) {
    Json choice = {{"index", 0}, {"text", reply.content}};
    choice["logprobs"] = logprobs ? completion_logprobs(reply.tokens, 0, tokenizer) : Json(nullptr);
    choice["finish_reason"] = finish_reason(finish.reason);
    Json out = base(info, "text_completion");
    out["choices"] = Json::array({choice});
    out["usage"] = usage_json(finish.usage);
    return out;
}

Json completion_chunk(const ResponseInfo& info, const runtime::Delta& delta, const runtime::Finish* finish,
                      bool logprobs, std::size_t text_offset, const tokenizer::Tokenizer& tokenizer) {
    Json choice = {{"index", 0}, {"text", delta.content}};
    choice["logprobs"] = logprobs && !delta.tokens.empty()
                             ? completion_logprobs(delta.tokens, text_offset, tokenizer)
                             : Json(nullptr);
    choice["finish_reason"] = finish != nullptr ? Json(finish_reason(finish->reason)) : Json(nullptr);
    Json out = base(info, "text_completion");
    out["choices"] = Json::array({choice});
    return out;
}

Json completion_usage_chunk(const ResponseInfo& info, const runtime::Usage& usage) {
    Json out = base(info, "text_completion");
    out["choices"] = Json::array();
    out["usage"] = usage_json(usage);
    return out;
}

std::string dump(const Json& json) { return json.dump(-1, ' ', false, Json::error_handler_t::replace); }

}  // namespace tunvord::server
