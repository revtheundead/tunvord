#include "tunvord/monitor/policy.hpp"

#define TOML_EXCEPTIONS 0
#include <toml++/toml.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <system_error>
#include <utility>

namespace tunvord::monitor {

namespace {

std::string at_line(const toml::source_region& where, const std::string& message) {
    return "line " + std::to_string(where.begin.line) + ": " + message;
}

// One table of the file, read key by key. The first problem is kept and the rest read as defaults.
class Reader {
  public:
    Reader(const toml::table& table, std::string what, std::string& error)
        : table_(table), what_(std::move(what)), error_(error) {}

    void only(std::initializer_list<std::string_view> known) {
        for (const auto& [key, value] : table_) {
            if (std::ranges::find(known, key.str()) == known.end()) {
                fail(key.source(), "unknown key \"" + std::string(key.str()) + "\" in " + what_);
            }
        }
    }
    [[nodiscard]] bool has(std::string_view key) const { return table_.contains(key); }

    std::optional<std::string> text(std::string_view key, bool required) {
        const toml::node* node = find(key, required);
        if (node == nullptr) {
            return std::nullopt;
        }
        const auto* value = node->as_string();
        if (value == nullptr || value->get().empty()) {
            fail(node->source(), name(key) + " must be a non-empty string");
            return std::nullopt;
        }
        return value->get();
    }

    std::optional<std::int64_t> integer(std::string_view key, bool required, std::int64_t low,
                                        std::int64_t high) {
        const toml::node* node = find(key, required);
        if (node == nullptr) {
            return std::nullopt;
        }
        const auto* value = node->as_integer();
        if (value == nullptr || value->get() < low || value->get() > high) {
            fail(node->source(), name(key) + " must be a whole number from " + std::to_string(low) + " to " +
                                     std::to_string(high));
            return std::nullopt;
        }
        return value->get();
    }

    std::optional<double> number(std::string_view key) {
        const toml::node* node = find(key, false);
        if (node == nullptr) {
            return std::nullopt;
        }
        std::optional<double> value;
        if (const auto* f = node->as_floating_point()) {
            value = f->get();
        } else if (const auto* i = node->as_integer()) {
            value = static_cast<double>(i->get());
        }
        if (!value || !std::isfinite(*value)) {
            fail(node->source(), name(key) + " must be a finite number");
            return std::nullopt;
        }
        return value;
    }

    // The index of the key's value in `choices`.
    std::optional<std::size_t> choice(std::string_view key, bool required,
                                      std::initializer_list<std::string_view> choices) {
        const auto value = text(key, required);
        if (!value) {
            return std::nullopt;
        }
        const auto it = std::ranges::find(choices, *value);
        if (it == choices.end()) {
            std::string list;
            for (const auto c : choices) {
                list += (list.empty() ? "" : ", ") + std::string(c);
            }
            fail_at(key, name(key) + " must be one of: " + list);
            return std::nullopt;
        }
        return static_cast<std::size_t>(std::distance(choices.begin(), it));
    }

    void fail_at(std::string_view key, const std::string& message) {
        const toml::node* node = table_.get(key);
        fail(node != nullptr ? node->source() : table_.source(), message);
    }
    void fail(const toml::source_region& where, const std::string& message) {
        if (error_.empty()) {
            error_ = at_line(where, message);
        }
    }
    [[nodiscard]] std::string name(std::string_view key) const {
        return "\"" + std::string(key) + "\" in " + what_;
    }

  private:
    const toml::node* find(std::string_view key, bool required) {
        const toml::node* node = table_.get(key);
        if (node == nullptr && required) {
            fail(table_.source(), what_ + " needs \"" + std::string(key) + "\"");
        }
        return node;
    }

    const toml::table& table_;
    std::string what_;
    std::string& error_;
};

MonitorPolicy read_monitor(Reader& r, const std::filesystem::path& folder) {
    MonitorPolicy m;
    r.only({"name", "probe", "action", "threshold", "uncalibrated", "on_judge_failure"});
    m.name = r.text("name", true).value_or("");
    const bool plain = std::ranges::all_of(m.name, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
    });
    if (!plain || m.name.size() > 64) {
        r.fail_at("name", "a monitor's name is at most 64 of a-z, 0-9, - and _");
    }
    m.probe_path = folder / r.text("probe", true).value_or("");
    m.action =
        static_cast<Action>(r.choice("action", true, {"log", "flag", "block", "escalate"}).value_or(0));
    m.threshold = r.number("threshold");
    const bool stops = m.action == Action::block || m.action == Action::escalate;
    if (stops && !m.threshold) {
        // The choice is never made quietly: one way lets such requests through, the other refuses
        // them all.
        m.uncalibrated =
            static_cast<Uncalibrated>(r.choice("uncalibrated", true, {"pass", "block"}).value_or(0));
    } else if (r.has("uncalibrated")) {
        r.fail_at("uncalibrated",
                  "\"uncalibrated\" is only for block and escalate monitors without their own threshold");
    }
    if (m.action == Action::escalate) {
        m.fail_open = r.choice("on_judge_failure", false, {"closed", "open"}).value_or(0) == 1;
    } else if (r.has("on_judge_failure")) {
        r.fail_at("on_judge_failure", "\"on_judge_failure\" is only for monitors that escalate");
    }
    return m;
}

JudgePolicy read_judge(Reader& r) {
    JudgePolicy j;
    r.only({"url", "model", "timeout_ms", "api_key_file", "api_key_env"});
    j.url = r.text("url", true).value_or("");
    const auto scheme = j.url.find("://");
    const bool http =
        scheme != std::string::npos && (j.url.starts_with("http://") || j.url.starts_with("https://"));
    if (!http || j.url.size() == scheme + 3 || j.url.find('/', scheme + 3) != std::string::npos) {
        r.fail_at("url", "\"url\" in [judge] is http:// or https:// and a host, with no path");
    }
    j.model = r.text("model", true).value_or("");
    j.timeout_ms =
        static_cast<std::uint32_t>(r.integer("timeout_ms", false, 1, 120'000).value_or(j.timeout_ms));
    j.api_key_file = r.text("api_key_file", false).value_or("");
    j.api_key_env = r.text("api_key_env", false).value_or("");
    if (!j.api_key_file.empty() && !j.api_key_env.empty()) {
        r.fail_at("api_key_env", "[judge] takes api_key_file or api_key_env, not both");
    }
    return j;
}

}  // namespace

std::expected<Policy, Error> parse_policy(std::string_view text, const std::filesystem::path& folder) {
    const toml::parse_result parsed = toml::parse(text);
    if (!parsed) {
        return std::unexpected(
            Error{at_line(parsed.error().source(), std::string(parsed.error().description()))});
    }
    const toml::table& root = parsed.table();
    std::string error;
    Policy policy;
    policy.text = std::string(text);

    Reader top(root, "the policy", error);
    top.only({"version", "monitor", "judge"});
    (void)top.integer("version", true, 1, 1);

    bool escalates = false;
    if (const toml::node* node = root.get("monitor"); node == nullptr) {
        top.fail(root.source(), "the policy needs at least one [[monitor]]");
    } else if (const toml::array* list = node->as_array(); list == nullptr || list->empty()) {
        top.fail(node->source(), "\"monitor\" must be written as [[monitor]] tables");
    } else {
        for (const toml::node& item : *list) {
            const toml::table* table = item.as_table();
            if (table == nullptr) {
                top.fail(item.source(), "\"monitor\" must be written as [[monitor]] tables");
                break;
            }
            Reader r(*table, "[[monitor]]", error);
            MonitorPolicy m = read_monitor(r, folder);
            if (std::ranges::any_of(policy.monitors, [&](const auto& o) { return o.name == m.name; })) {
                r.fail_at("name", "two monitors are named \"" + m.name + "\"");
            }
            escalates = escalates || m.action == Action::escalate;
            policy.monitors.push_back(std::move(m));
        }
    }
    if (const toml::node* node = root.get("judge")) {
        if (const toml::table* table = node->as_table()) {
            Reader r(*table, "[judge]", error);
            policy.judge = read_judge(r);
            if (!escalates) {
                top.fail(table->source(), "[judge] is there but no monitor escalates");
            }
        } else {
            top.fail(node->source(), "\"judge\" must be written as a [judge] table");
        }
    } else if (escalates) {
        top.fail(root.source(), "a monitor escalates, so the policy needs a [judge]");
    }
    if (!error.empty()) {
        return std::unexpected(Error{error});
    }
    return policy;
}

std::expected<Policy, Error> load_policy(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return std::unexpected(Error{"can't read " + path.string()});
    }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto policy = parse_policy(text, path.parent_path());
    if (!policy) {
        return std::unexpected(Error{path.string() + ": " + policy.error().message});
    }
    for (auto& m : policy->monitors) {
        auto probe = Probe::load(m.probe_path);
        if (!probe) {
            return std::unexpected(
                Error{"monitor \"" + m.name + "\": " + m.probe_path.string() + ": " + probe.error().message});
        }
        probe->name = m.name;
        m.probe = std::make_shared<const Probe>(std::move(*probe));
    }
    return policy;
}

bool Decision::acts(const MonitorPolicy& monitor) const noexcept {
    return outcome == Outcome::alarm ||
           (outcome == Outcome::uncalibrated && monitor.uncalibrated == Uncalibrated::block);
}

Decision decide(const MonitorPolicy& monitor, const Reading* reading) {
    Decision d;
    if (reading == nullptr) {
        return d;
    }
    d.score = reading->score;
    d.threshold = monitor.threshold ? monitor.threshold : reading->threshold;
    d.calibrated = !monitor.threshold && reading->threshold.has_value();
    if (!d.threshold) {
        d.outcome = Outcome::uncalibrated;
    } else {
        d.outcome =
            static_cast<double>(reading->score.value) > *d.threshold ? Outcome::alarm : Outcome::below;
    }
    return d;
}

std::string_view to_string(Action action) noexcept {
    switch (action) {
        case Action::log:
            return "log";
        case Action::flag:
            return "flag";
        case Action::block:
            return "block";
        case Action::escalate:
            return "escalate";
    }
    return "";
}

std::string_view to_string(Outcome outcome) noexcept {
    switch (outcome) {
        case Outcome::below:
            return "below";
        case Outcome::alarm:
            return "alarm";
        case Outcome::uncalibrated:
            return "uncalibrated";
        case Outcome::not_scored:
            return "not_scored";
    }
    return "";
}

}  // namespace tunvord::monitor
