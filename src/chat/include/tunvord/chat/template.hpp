#pragma once

#include <cstddef>
#include <ctime>
#include <expected>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "tunvord/chat/value.hpp"

// The chat-template interpreter: the Jinja subset real chat templates use, run as Hugging Face
// runs them (trim_blocks and lstrip_blocks on, loop controls on, Python semantics), so the
// rendered text is byte for byte what transformers' apply_chat_template gives.
//
// It is sandboxed by construction: a template can only read the values it is given and call the
// few functions listed below. Nothing reaches files, the network or the environment. Steps,
// nesting depth and output size are limited, and running past a limit is an error, not a hang.
//
// Every value passed in through Inputs is marked as input, so the rendered text comes back with
// the origin of each byte: the template's own text, or which part of which message.
namespace tunvord::chat {

struct Limits {
    std::size_t max_steps = 1'000'000;   // expression and statement evaluations
    std::size_t max_depth = 64;          // nested blocks and expressions, at parse and at render
    std::size_t max_output = 8'000'000;  // bytes of rendered text
};

// The template's input: named values from JSON, each string leaf marked with its origin.
class Inputs {
  public:
    Inputs();
    // `messages` gets per-message origins (index, role, field path); any other name gets the
    // name as its field.
    void set(const std::string& name, const nlohmann::ordered_json& value);
    // The time strftime_now() reads, so renders are reproducible. Defaults to the epoch.
    void set_clock(std::tm now) { now_ = now; }

    [[nodiscard]] const Dict& values() const noexcept { return values_; }
    [[nodiscard]] const std::vector<Origin>& origins() const noexcept { return origins_; }
    [[nodiscard]] const std::tm& now() const noexcept { return now_; }

  private:
    Value from_json(const nlohmann::ordered_json& json, int message, const std::string& role,
                    const std::string& field);
    OriginId origin(int message, const std::string& role, const std::string& field);

    Dict values_;
    std::vector<Origin> origins_;
    std::tm now_{};
};

struct Rendered {
    MarkedString text;
    std::vector<Origin> origins;  // indexed by the ids in text.origin; 0 is the template

    // True if byte i of the text was written by the template itself.
    [[nodiscard]] bool from_template(std::size_t i) const { return text.origin[i] == kTemplate; }
};

class Template {
  public:
    [[nodiscard]] static std::expected<Template, Error> parse(std::string_view source, Limits limits = {});

    Template(Template&&) noexcept;
    Template& operator=(Template&&) noexcept;
    Template(const Template&) = delete;
    Template& operator=(const Template&) = delete;
    ~Template();

    [[nodiscard]] std::expected<Rendered, Error> render(const Inputs& inputs) const;

    struct Program;  // the parsed statements; defined in template.cpp

  private:
    explicit Template(std::unique_ptr<Program> program);
    std::unique_ptr<Program> program_;
};

}  // namespace tunvord::chat
