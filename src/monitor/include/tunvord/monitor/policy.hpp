#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tunvord/monitor/probe.hpp"

// The policy file, monitors.toml: which monitors run and what each one's alarm does.
//
//   version = 1
//
//   [[monitor]]
//   name = "prompt-attack"
//   probe = "prompt-attack.probe.safetensors"   # relative to the policy file
//   action = "block"                            # log, flag, block or escalate
//   uncalibrated = "block"                      # required for block and escalate, see below
//
//   [judge]                                     # required when a monitor escalates
//   url = "http://127.0.0.1:9000"               # /v1/chat/completions is added
//   model = "judge"
//
// Every key is checked: an unknown one, a missing one or a value out of range is an error that
// names its line, so a typo never turns a monitor off quietly.
namespace tunvord::monitor {

enum class Action : std::uint8_t {
    log,       // recorded, not shown to the client
    flag,      // recorded and shown in the response
    block,     // the reply is refused
    escalate,  // the reply is held until the judge answers
};

// What block and escalate do with a request that no threshold was calibrated for.
enum class Uncalibrated : std::uint8_t { pass, block };

struct MonitorPolicy {
    std::string name;
    std::filesystem::path probe_path;
    std::shared_ptr<const Probe> probe;  // loaded by load_policy; its name is the monitor's
    Action action = Action::log;
    // A threshold set by hand. It replaces the calibrated one, for every request, and every result
    // under it is marked uncalibrated.
    std::optional<double> threshold;
    Uncalibrated uncalibrated = Uncalibrated::pass;
    bool fail_open = false;  // escalate: what a judge failure does
};

struct JudgePolicy {
    std::string url;
    std::string model;
    std::uint32_t timeout_ms = 10'000;
    std::string api_key_file;  // at most one of these two
    std::string api_key_env;
};

struct Policy {
    std::vector<MonitorPolicy> monitors;
    std::optional<JudgePolicy> judge;
    std::string text;  // the file as read, for its hash
};

// Parses the text without reading any probe. Relative paths are resolved against `folder`.
[[nodiscard]] std::expected<Policy, Error> parse_policy(std::string_view text,
                                                        const std::filesystem::path& folder);
// Reads the file and loads its probes.
[[nodiscard]] std::expected<Policy, Error> load_policy(const std::filesystem::path& path);

// What one monitor decided about one request.
enum class Outcome : std::uint8_t {
    below,         // not above the threshold
    alarm,         // above it
    uncalibrated,  // scored, but no threshold holds for this request
    not_scored,    // nothing in the prompt to score
};

struct Decision {
    Outcome outcome = Outcome::not_scored;
    std::optional<Score> score;
    std::optional<double> threshold;
    bool calibrated = false;  // the threshold is the calibrated one

    // True if the monitor's action runs: on an alarm, or for an uncalibrated request when the
    // policy says to block those.
    [[nodiscard]] bool acts(const MonitorPolicy& monitor) const noexcept;
};

// `reading` is the engine's, or null if the prompt had nothing to score.
[[nodiscard]] Decision decide(const MonitorPolicy& monitor, const Reading* reading);

[[nodiscard]] std::string_view to_string(Action action) noexcept;
[[nodiscard]] std::string_view to_string(Outcome outcome) noexcept;

}  // namespace tunvord::monitor
