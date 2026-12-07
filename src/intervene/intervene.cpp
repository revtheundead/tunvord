#include "tunvord/intervene/intervene.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <set>
#include <utility>

namespace tunvord::intervene {

namespace {

constexpr int kSchemaMajor = 1;
constexpr int kSchemaMinor = 1;

std::unexpected<Error> fail(std::string message) { return std::unexpected(Error{std::move(message)}); }

// SplitMix64: a counter-based generator, so position n's draw doesn't depend on any other.
std::uint64_t mix(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

bool is_extension(std::string_view key) { return key.starts_with("x-"); }

std::optional<std::size_t> parse_size(std::string_view text) {
    std::size_t value = 0;
    const char* begin = text.begin() == text.end() ? nullptr : &*text.begin();
    const char* end = begin == nullptr ? nullptr : begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end || text.empty()) {
        return std::nullopt;
    }
    return value;
}

std::expected<float, Error> finite(const Json& json, std::string_view what) {
    if (!json.is_number()) {
        return fail(std::string(what) + " must be a number");
    }
    const double v = json.get<double>();
    if (!std::isfinite(v) || std::abs(v) > 1e30) {
        return fail(std::string(what) + " must be a finite number");
    }
    return static_cast<float>(v);
}

// A whole number of 0 or more, whether JSON typed it signed or unsigned.
bool whole(const Json& json) {
    return json.is_number_unsigned() || (json.is_number_integer() && json.get<std::int64_t>() >= 0);
}

std::expected<std::size_t, Error> index(const Json& json, std::string_view what) {
    if (!whole(json)) {
        return fail(std::string(what) + " must be a whole number, 0 or more");
    }
    return json.get<std::size_t>();
}

// Every key of `object` must be one of `known`, or an x- extension. A newer minor version may add
// optional fields this reader doesn't know, which are then skipped.
std::expected<void, Error> known_keys(const Json& object, std::initializer_list<std::string_view> known,
                                      std::string_view where, bool newer_minor) {
    for (const auto& [key, value] : object.items()) {
        if (is_extension(key) || std::ranges::find(known, key) != known.end() || newer_minor) {
            continue;
        }
        return fail("unknown field \"" + key + "\" in " + std::string(where));
    }
    return {};
}

std::expected<std::vector<float>, Error> tensor(const Json& tensors, std::string_view name, std::size_t size,
                                                const TensorLookup& lookup, std::string_view where) {
    const std::string what = std::string(where) + " tensor \"" + std::string(name) + "\"";
    if (!tensors.is_object() || !tensors.contains(name)) {
        return fail(what + " is missing");
    }
    const Json& t = tensors.at(name);
    std::vector<float> values;
    if (t.is_array()) {
        if (t.size() != size) {
            return fail(what + " has " + std::to_string(t.size()) + " values; the model needs " +
                        std::to_string(size));
        }
        values.reserve(size);
        for (const auto& v : t) {
            auto f = finite(v, what);
            if (!f) {
                return std::unexpected(f.error());
            }
            values.push_back(*f);
        }
        return values;
    }
    if (!t.is_string() || !lookup) {
        return fail(what + " must be an array of numbers");
    }
    auto found = lookup(t.get<std::string>());
    if (!found) {
        return fail(what + " refers to " + t.get<std::string>() + ", which this server doesn't have");
    }
    if (found->size() != size) {
        return fail(what + " has " + std::to_string(found->size()) + " values; the model needs " +
                    std::to_string(size));
    }
    for (float v : *found) {
        if (!std::isfinite(v)) {
            return fail(what + " holds a value that isn't finite");
        }
    }
    return std::move(*found);
}

std::string_view to_string(NeuronOp::Mode mode) {
    switch (mode) {
        case NeuronOp::Mode::off:
            return "off";
        case NeuronOp::Mode::clamp:
            return "clamp";
        case NeuronOp::Mode::amplify:
            return "amplify";
        case NeuronOp::Mode::add:
            return "add";
    }
    return "off";
}

std::optional<NeuronOp::Mode> parse_mode(std::string_view name) {
    if (name == "off") {
        return NeuronOp::Mode::off;
    }
    if (name == "clamp") {
        return NeuronOp::Mode::clamp;
    }
    if (name == "amplify") {
        return NeuronOp::Mode::amplify;
    }
    if (name == "add") {
        return NeuronOp::Mode::add;
    }
    return std::nullopt;
}

std::size_t slot(model::Site site) { return site == model::Site::resid_post ? 0 : 1; }

}  // namespace

std::string_view to_string(Segment segment) noexcept {
    switch (segment) {
        case Segment::prompt:
            return "prompt";
        case Segment::thinking:
            return "thinking";
        case Segment::answer:
            return "answer";
        case Segment::generated:
            return "generated";
        case Segment::all:
            return "all";
    }
    return "generated";
}

std::optional<Segment> parse_segment(std::string_view name) noexcept {
    for (Segment s :
         {Segment::prompt, Segment::thinking, Segment::answer, Segment::generated, Segment::all}) {
        if (to_string(s) == name) {
            return s;
        }
    }
    return std::nullopt;
}

bool Schedule::selects(std::size_t offset) const noexcept {
    if (offset < begin || (end && offset >= *end)) {
        return false;
    }
    if (every_n > 1 && (offset - begin) % every_n != 0) {
        return false;
    }
    if (fraction >= 1.0) {
        return true;
    }
    const double u = static_cast<double>(mix(seed ^ mix(offset)) >> 11U) * 0x1.0p-53;
    return u < fraction;
}

Json Schedule::to_json() const {
    Json j = {{"segment", to_string(segment)}, {"tokens", {begin, end ? Json(*end) : Json(nullptr)}}};
    if (every_n != 1) {
        j["every_n"] = every_n;
    }
    if (fraction < 1.0) {
        j["fraction"] = fraction;
        j["seed"] = seed;
    }
    return j;
}

std::expected<Schedule, Error> Schedule::from_json(const Json& json) {
    Schedule s;
    if (json.is_null()) {
        return s;
    }
    if (!json.is_object()) {
        return fail("a schedule must be an object");
    }
    if (auto ok = known_keys(json, {"segment", "tokens", "every_n", "fraction", "seed", "after_alarm"},
                             "a schedule", false);
        !ok) {
        return std::unexpected(ok.error());
    }
    if (json.contains("after_alarm")) {
        return fail("after_alarm schedules arrive with the steer op; this version can't run them");
    }
    if (json.contains("segment")) {
        const auto& seg = json["segment"];
        auto parsed = seg.is_string() ? parse_segment(seg.get<std::string>()) : std::nullopt;
        if (!parsed) {
            return fail("a schedule's segment is prompt, thinking, answer, generated or all");
        }
        s.segment = *parsed;
    }
    if (json.contains("tokens")) {
        const auto& t = json["tokens"];
        if (!t.is_array() || t.size() != 2 || !whole(t[0]) || !(t[1].is_null() || whole(t[1]))) {
            return fail("a schedule's tokens is [first, end], end null for the segment's end");
        }
        s.begin = t[0].get<std::size_t>();
        if (!t[1].is_null()) {
            s.end = t[1].get<std::size_t>();
            if (*s.end <= s.begin) {
                return fail("a schedule's tokens range is empty");
            }
        }
    }
    if (json.contains("every_n")) {
        auto n = index(json["every_n"], "every_n");
        if (!n || *n == 0) {
            return fail("every_n must be 1 or more");
        }
        s.every_n = *n;
    }
    if (json.contains("fraction")) {
        auto f = finite(json["fraction"], "fraction");
        if (!f || *f <= 0 || *f > 1) {
            return fail("fraction must be more than 0 and at most 1");
        }
        s.fraction = json["fraction"].get<double>();
    }
    if (json.contains("seed")) {
        if (!whole(json["seed"])) {
            return fail("seed must be a whole number, 0 or more");
        }
        s.seed = json["seed"].get<std::uint64_t>();
    }
    return s;
}

std::string HookSite::name() const {
    return "blocks." + std::to_string(layer) +
           (site == model::Site::resid_post ? ".hook_resid_post" : ".mlp.hook_post");
}

std::expected<HookSite, Error> HookSite::parse(std::string_view name) {
    constexpr std::string_view kBlocks = "blocks.";
    if (!name.starts_with(kBlocks)) {
        return fail("unknown hook site \"" + std::string(name) + "\"");
    }
    const std::string_view rest = name.substr(kBlocks.size());
    const std::size_t dot = rest.find('.');
    const auto layer = parse_size(rest.substr(0, dot));
    if (dot == std::string_view::npos || !layer) {
        return fail("unknown hook site \"" + std::string(name) + "\"");
    }
    const std::string_view hook = rest.substr(dot + 1);
    if (hook == "hook_resid_post") {
        return HookSite{*layer, model::Site::resid_post};
    }
    if (hook == "mlp.hook_post") {
        return HookSite{*layer, model::Site::mlp_post};
    }
    return fail("hook site \"" + std::string(name) + "\" isn't one ops can write yet");
}

ConceptOp::ConceptOp(std::size_t layer, std::vector<float> direction, float norm, float strength)
    : layer_(layer), direction_(std::move(direction)), norm_(norm), strength_(strength) {
    double sum = 0;
    for (float v : direction_) {
        sum += static_cast<double>(v) * v;
    }
    const double length = std::sqrt(sum);
    if (length > 0) {
        for (float& v : direction_) {
            v = static_cast<float>(v / length);
        }
    }
}

std::vector<HookSite> ConceptOp::sites() const { return {{layer_, model::Site::resid_post}}; }

void ConceptOp::apply(const HookSite& /*at*/, std::size_t /*offset*/, std::span<float> values) const {
    const float scale = strength_ * norm_;
    const std::size_t n = std::min(values.size(), direction_.size());
    for (std::size_t i = 0; i < n; ++i) {
        values[i] += scale * direction_[i];
    }
}

Json ConceptOp::params() const { return {{"strength", strength_}, {"norm", norm_}}; }

std::map<std::string, std::vector<float>> ConceptOp::tensors() const { return {{"direction", direction_}}; }

VectorOp::VectorOp(std::size_t layer, std::vector<float> vector, float scale)
    : layer_(layer), vector_(std::move(vector)), scale_(scale) {}

std::vector<HookSite> VectorOp::sites() const { return {{layer_, model::Site::resid_post}}; }

void VectorOp::apply(const HookSite& /*at*/, std::size_t /*offset*/, std::span<float> values) const {
    const std::size_t n = std::min(values.size(), vector_.size());
    for (std::size_t i = 0; i < n; ++i) {
        values[i] += scale_ * vector_[i];
    }
}

Json VectorOp::params() const { return {{"scale", scale_}}; }

std::map<std::string, std::vector<float>> VectorOp::tensors() const { return {{"vector", vector_}}; }

NeuronOp::NeuronOp(std::vector<Neuron> neurons, Mode mode, float strength)
    : neurons_(std::move(neurons)), mode_(mode), strength_(strength) {
    std::ranges::stable_sort(neurons_, {}, &Neuron::layer);
}

std::vector<HookSite> NeuronOp::sites() const {
    std::vector<HookSite> out;
    for (const auto& n : neurons_) {
        if (out.empty() || out.back().layer != n.layer) {
            out.push_back({n.layer, model::Site::mlp_post});
        }
    }
    return out;
}

void NeuronOp::apply(const HookSite& at, std::size_t /*offset*/, std::span<float> values) const {
    const auto first = std::ranges::lower_bound(neurons_, at.layer, {}, &Neuron::layer);
    for (auto it = first; it != neurons_.end() && it->layer == at.layer; ++it) {
        if (it->index >= values.size()) {
            continue;
        }
        float& x = values[it->index];
        switch (mode_) {
            case Mode::off:
                x = 0;
                break;
            case Mode::clamp:
                x = strength_;
                break;
            case Mode::amplify:
                x *= strength_;
                break;
            case Mode::add:
                x += strength_ * it->delta;
                break;
        }
    }
}

Json NeuronOp::params() const {
    Json list = Json::array();
    for (const auto& n : neurons_) {
        list.push_back({n.layer, n.index, n.delta});
    }
    return {{"mode", to_string(mode_)}, {"strength", strength_}, {"neurons", list}};
}

TransplantOp::TransplantOp(std::size_t layer, std::size_t begin, std::vector<float> source,
                           std::size_t hidden, float alpha, Json about)
    : layer_(layer), source_(std::move(source)), hidden_(hidden), alpha_(alpha), about_(std::move(about)) {
    schedule.segment = Segment::prompt;
    schedule.begin = begin;
    schedule.end = begin + (hidden_ == 0 ? 0 : source_.size() / hidden_);
}

std::vector<HookSite> TransplantOp::sites() const { return {{layer_, model::Site::resid_post}}; }

void TransplantOp::apply(const HookSite& /*at*/, std::size_t offset, std::span<float> values) const {
    const std::size_t row = offset - schedule.begin;
    if ((row + 1) * hidden_ > source_.size() || values.size() != hidden_) {
        return;
    }
    const float* src = source_.data() + row * hidden_;
    for (std::size_t i = 0; i < hidden_; ++i) {
        values[i] = (1 - alpha_) * values[i] + alpha_ * src[i];
    }
}

Json TransplantOp::params() const {
    Json p = {{"alpha", alpha_},
              {"begin", schedule.begin},
              {"rows", source_.size() / std::max<std::size_t>(hidden_, 1)}};
    if (!about_.empty()) {
        p["about"] = about_;
    }
    return p;
}

std::map<std::string, std::vector<float>> TransplantOp::tensors() const { return {{"source", source_}}; }

std::vector<std::string> Behaviour::hooks() const {
    std::set<std::string> names;
    for (const auto& op : ops) {
        for (const auto& s : op->sites()) {
            names.insert(s.name());
        }
    }
    return {names.begin(), names.end()};
}

bool Behaviour::edits_prompt() const {
    return std::ranges::any_of(ops, [](const auto& op) {
        return op->schedule.segment == Segment::prompt || op->schedule.segment == Segment::all;
    });
}

namespace {

Json op_json(const Op& op, std::size_t i, bool inline_tensors) {
    Json j = {{"op", op.name()}};
    const auto sites = op.sites();
    if (op.name() == "neurons") {
        j["site"] = "mlp.hook_post";
    } else if (!sites.empty()) {
        j["site"] = sites.front().name();
    }
    j["params"] = op.params();
    Json tensors = Json::object();
    for (const auto& [name, values] : op.tensors()) {
        tensors[name] = inline_tensors ? Json(values) : Json("ops." + std::to_string(i) + "." + name);
    }
    if (!tensors.empty()) {
        j["tensors"] = tensors;
    }
    if (op.name() != "transplant") {
        j["schedule"] = op.schedule.to_json();
    }
    return j;
}

}  // namespace

Json Behaviour::manifest(bool inline_tensors) const {
    Json list = Json::array();
    for (std::size_t i = 0; i < ops.size(); ++i) {
        list.push_back(op_json(*ops[i], i, inline_tensors));
    }
    Json m = {{"schema_version", kSchemaVersion},
              {"name", name},
              {"base_model", base_model},
              {"model_sha256", model_sha256},
              {"hooks", hooks()},
              {"provenance", provenance},
              {"ops", list}};
    if (!ui.empty()) {
        m["ui"] = ui;
    }
    return m;
}

std::string Behaviour::canonical() const {
    Json list = Json::array();
    for (std::size_t i = 0; i < ops.size(); ++i) {
        list.push_back(op_json(*ops[i], i, false));
    }
    std::string out = list.dump();
    for (const auto& op : ops) {
        for (const auto& [tensor_name, values] : op->tensors()) {
            out += '\0';
            out += tensor_name;
            out += '\0';
            const auto* bytes = reinterpret_cast<const char*>(values.data());
            out.append(bytes, values.size() * sizeof(float));
        }
    }
    return out;
}

std::map<std::string, std::vector<float>> Behaviour::named_tensors() const {
    std::map<std::string, std::vector<float>> out;
    for (std::size_t i = 0; i < ops.size(); ++i) {
        for (auto& [tensor_name, values] : ops[i]->tensors()) {
            out.emplace("ops." + std::to_string(i) + "." + tensor_name, std::move(values));
        }
    }
    return out;
}

namespace {

std::expected<std::shared_ptr<const Op>, Error> make_op(const Json& j, std::size_t i, const Target& target,
                                                        const TensorLookup& lookup, bool newer_minor) {
    const std::string where = "op " + std::to_string(i);
    if (!j.is_object() || !j.contains("op") || !j["op"].is_string()) {
        return fail(where + " needs an \"op\" name");
    }
    if (auto ok = known_keys(j, {"op", "site", "params", "tensors", "schedule", "ui"}, where, newer_minor);
        !ok) {
        return std::unexpected(ok.error());
    }
    const std::string name = j["op"].get<std::string>();
    const Json params = j.value("params", Json::object());
    if (!params.is_object()) {
        return fail(where + "'s params must be an object");
    }
    const Json tensors = j.value("tensors", Json::object());
    auto schedule = Schedule::from_json(j.value("schedule", Json(nullptr)));
    if (!schedule) {
        return fail(where + ": " + schedule.error().message);
    }
    auto site = [&]() -> std::expected<HookSite, Error> {
        if (!j.contains("site") || !j["site"].is_string()) {
            return fail(where + " needs a site");
        }
        auto s = HookSite::parse(j["site"].get<std::string>());
        if (!s) {
            return fail(where + ": " + s.error().message);
        }
        if (s->layer >= target.layers) {
            return fail(where + "'s site " + s->name() + " isn't in this model, which has " +
                        std::to_string(target.layers) + " layers");
        }
        return s;
    };

    if (name == "concept") {
        auto s = site();
        if (!s) {
            return std::unexpected(s.error());
        }
        if (s->site != model::Site::resid_post) {
            return fail(where + ": a concept writes a hook_resid_post site");
        }
        if (auto ok = known_keys(params, {"strength", "norm"}, where + "'s params", newer_minor); !ok) {
            return std::unexpected(ok.error());
        }
        auto strength = finite(params.value("strength", Json(nullptr)), where + "'s strength");
        auto norm = finite(params.value("norm", Json(nullptr)), where + "'s norm");
        if (!strength || !norm) {
            return std::unexpected(!strength ? strength.error() : norm.error());
        }
        if (*norm <= 0) {
            return fail(where + "'s norm must be more than 0");
        }
        auto direction = tensor(tensors, "direction", target.hidden, lookup, where);
        if (!direction) {
            return std::unexpected(direction.error());
        }
        if (std::ranges::all_of(*direction, [](float v) { return v == 0; })) {
            return fail(where + "'s direction is all zeros");
        }
        auto op = std::make_shared<ConceptOp>(s->layer, std::move(*direction), *norm, *strength);
        op->schedule = *schedule;
        return op;
    }

    if (name == "vector") {
        auto s = site();
        if (!s) {
            return std::unexpected(s.error());
        }
        if (s->site != model::Site::resid_post) {
            return fail(where + ": a vector writes a hook_resid_post site");
        }
        if (auto ok = known_keys(params, {"scale"}, where + "'s params", newer_minor); !ok) {
            return std::unexpected(ok.error());
        }
        auto scale = finite(params.value("scale", Json(1.0)), where + "'s scale");
        if (!scale) {
            return std::unexpected(scale.error());
        }
        auto vector = tensor(tensors, "vector", target.hidden, lookup, where);
        if (!vector) {
            return std::unexpected(vector.error());
        }
        auto op = std::make_shared<VectorOp>(s->layer, std::move(*vector), static_cast<float>(*scale));
        op->schedule = *schedule;
        return op;
    }

    if (name == "neurons") {
        if (j.contains("site") && j["site"] != "mlp.hook_post") {
            return fail(where + ": neurons write mlp.hook_post; each neuron names its layer");
        }
        if (auto ok = known_keys(params, {"mode", "strength", "neurons"}, where + "'s params", newer_minor);
            !ok) {
            return std::unexpected(ok.error());
        }
        const auto mode = params.contains("mode") && params["mode"].is_string()
                              ? parse_mode(params["mode"].get<std::string>())
                              : std::nullopt;
        if (!mode) {
            return fail(where + "'s mode is off, clamp, amplify or add");
        }
        float strength = 0;
        if (*mode != NeuronOp::Mode::off) {
            auto s = finite(params.value("strength", Json(nullptr)), where + "'s strength");
            if (!s) {
                return std::unexpected(s.error());
            }
            strength = *s;
        }
        const Json& list = params.value("neurons", Json(nullptr));
        if (!list.is_array() || list.empty()) {
            return fail(where + " needs a list of neurons, [layer, index] or [layer, index, delta]");
        }
        if (list.size() > kMaxNeurons) {
            return fail(where + " names " + std::to_string(list.size()) + " neurons; the limit is " +
                        std::to_string(kMaxNeurons));
        }
        std::vector<NeuronOp::Neuron> neurons;
        neurons.reserve(list.size());
        for (const auto& n : list) {
            if (!n.is_array() || n.size() < 2 || n.size() > 3) {
                return fail(where + ": each neuron is [layer, index] or [layer, index, delta]");
            }
            auto layer = index(n[0], where + "'s neuron layer");
            auto idx = index(n[1], where + "'s neuron index");
            if (!layer || !idx) {
                return std::unexpected(!layer ? layer.error() : idx.error());
            }
            if (*layer >= target.layers || *idx >= target.ffn) {
                return fail(where + ": neuron " + std::to_string(*layer) + "#" + std::to_string(*idx) +
                            " isn't in this model, which has " + std::to_string(target.layers) +
                            " layers of " + std::to_string(target.ffn) + " neurons");
            }
            float delta = 1;
            if (n.size() == 3) {
                auto d = finite(n[2], where + "'s neuron delta");
                if (!d) {
                    return std::unexpected(d.error());
                }
                delta = *d;
            }
            neurons.push_back({*layer, *idx, delta});
        }
        auto op = std::make_shared<NeuronOp>(std::move(neurons), *mode, strength);
        op->schedule = *schedule;
        return op;
    }

    if (name == "transplant") {
        auto s = site();
        if (!s) {
            return std::unexpected(s.error());
        }
        if (s->site != model::Site::resid_post) {
            return fail(where + ": a transplant writes a hook_resid_post site");
        }
        if (j.contains("schedule")) {
            return fail(where + ": a transplant's span is its params' begin and rows, not a schedule");
        }
        if (auto ok =
                known_keys(params, {"alpha", "begin", "rows", "about"}, where + "'s params", newer_minor);
            !ok) {
            return std::unexpected(ok.error());
        }
        auto alpha = finite(params.value("alpha", Json(nullptr)), where + "'s alpha");
        auto begin = index(params.value("begin", Json(nullptr)), where + "'s begin");
        auto rows = index(params.value("rows", Json(nullptr)), where + "'s rows");
        if (!alpha || !begin || !rows) {
            return std::unexpected(!alpha ? alpha.error() : !begin ? begin.error() : rows.error());
        }
        if (*rows == 0 || *rows > kMaxTransplantRows) {
            return fail(where + "'s rows must be 1 to " + std::to_string(kMaxTransplantRows));
        }
        auto source = tensor(tensors, "source", *rows * target.hidden, lookup, where);
        if (!source) {
            return std::unexpected(source.error());
        }
        return std::make_shared<TransplantOp>(s->layer, *begin, std::move(*source), target.hidden, *alpha,
                                              params.value("about", Json::object()));
    }

    return fail(where + " is \"" + name + "\", which this version doesn't know");
}

}  // namespace

std::expected<Loaded, Error> from_manifest(const Json& m, const Target& target, const TensorLookup& lookup) {
    if (!m.is_object()) {
        return fail("a behaviour must be a JSON object");
    }
    Loaded out;
    bool newer_minor = false;
    if (m.contains("schema_version")) {
        const auto& v = m["schema_version"];
        const std::string text = v.is_string() ? v.get<std::string>() : "";
        const std::size_t dot = text.find('.');
        const auto major = parse_size(std::string_view(text).substr(0, dot));
        const auto minor =
            dot == std::string::npos ? std::nullopt : parse_size(std::string_view(text).substr(dot + 1));
        if (!major || !minor) {
            return fail("schema_version must be \"major.minor\"");
        }
        if (*major != kSchemaMajor) {
            return fail("this behaviour is schema " + text + "; this version reads " +
                        std::string(kSchemaVersion));
        }
        newer_minor = *minor > static_cast<std::size_t>(kSchemaMinor);
        if (newer_minor) {
            out.warnings.push_back("written by a newer version (schema " + text +
                                   "); fields this version doesn't know are skipped");
        }
    }
    if (auto ok = known_keys(
            m, {"schema_version", "name", "base_model", "model_sha256", "hooks", "provenance", "ops", "ui"},
            "the behaviour", newer_minor);
        !ok) {
        return std::unexpected(ok.error());
    }
    Behaviour& b = out.behaviour;
    auto text = [&](std::string_view key) -> std::expected<std::string, Error> {
        if (!m.contains(key)) {
            return std::string();
        }
        if (!m[key].is_string()) {
            return fail(std::string(key) + " must be a string");
        }
        return m[key].get<std::string>();
    };
    auto name = text("name");
    auto base = text("base_model");
    auto sha = text("model_sha256");
    if (!name || !base || !sha) {
        return std::unexpected(!name ? name.error() : !base ? base.error() : sha.error());
    }
    b.name = *name;
    b.base_model = base->empty() ? target.base_model : *base;
    b.model_sha256 = sha->empty() ? target.model_sha256 : *sha;
    if (!target.base_model.empty() && b.base_model != target.base_model) {
        return fail("this behaviour was made for " + b.base_model + "; the server runs " + target.base_model);
    }
    if (!target.model_sha256.empty() && b.model_sha256 != target.model_sha256) {
        out.warnings.push_back("made with a different file of " + b.base_model +
                               " (another quantisation, perhaps); a direction usually carries over");
    }
    if (m.contains("hooks")) {
        if (!m["hooks"].is_array()) {
            return fail("hooks must be a list of hook site names");
        }
        for (const auto& h : m["hooks"]) {
            auto s = h.is_string() ? HookSite::parse(h.get<std::string>()) : fail("hooks must be names");
            if (!s) {
                return fail("hooks: " + s.error().message);
            }
            if (s->layer >= target.layers) {
                return fail("this behaviour uses " + s->name() + ", which this model doesn't have");
            }
        }
    }
    b.provenance = m.value("provenance", Json::object());
    b.ui = m.value("ui", Json::object());
    if (!b.provenance.is_object() || !b.ui.is_object()) {
        return fail("provenance and ui must be objects");
    }
    const Json& ops = m.value("ops", Json(nullptr));
    if (!ops.is_array()) {
        return fail("a behaviour needs an ops list");
    }
    if (ops.size() > kMaxOps) {
        return fail("a behaviour holds at most " + std::to_string(kMaxOps) + " ops");
    }
    for (std::size_t i = 0; i < ops.size(); ++i) {
        auto op = make_op(ops[i], i, target, lookup, newer_minor);
        if (!op) {
            return std::unexpected(op.error());
        }
        b.ops.push_back(std::move(*op));
    }
    return out;
}

Pipeline::Pipeline(std::vector<std::shared_ptr<const Op>> ops, std::size_t layers)
    : ops_(std::move(ops)), by_site_(layers) {
    for (std::size_t i = 0; i < ops_.size(); ++i) {
        for (const auto& s : ops_[i]->sites()) {
            if (s.layer < by_site_.size()) {
                by_site_[s.layer][slot(s.site)].push_back(i);
            }
        }
    }
}

bool Pipeline::edits(std::size_t layer, model::Site site) const noexcept {
    return layer < by_site_.size() && !by_site_[layer][slot(site)].empty();
}

void Pipeline::edit(std::size_t layer, model::Site site, std::size_t position,
                    std::span<float> values) const {
    const HookSite at{layer, site};
    for (std::size_t i : by_site_[layer][slot(site)]) {
        const Op& op = *ops_[i];
        const auto off = offset(op.schedule.segment, position);
        if (off && op.schedule.selects(*off)) {
            op.apply(at, *off, values);
        }
    }
}

void Pipeline::enter(Segment segment, std::size_t position) noexcept {
    if (segment == current_ || segment == Segment::generated) {
        return;
    }
    if (current_ == Segment::prompt) {
        generated_start_ = position;
    }
    if (segment == Segment::thinking && !thinking_start_) {
        thinking_start_ = position;
    }
    if (segment == Segment::answer && !answer_start_) {
        answer_start_ = position;
    }
    current_ = segment;
}

std::optional<std::size_t> Pipeline::offset(Segment wanted, std::size_t position) const noexcept {
    switch (wanted) {
        case Segment::prompt:
            return current_ == Segment::prompt ? std::optional(position) : std::nullopt;
        case Segment::generated:
            return current_ != Segment::prompt && generated_start_
                       ? std::optional(position - *generated_start_)
                       : std::nullopt;
        case Segment::thinking:
            return current_ == Segment::thinking && thinking_start_
                       ? std::optional(position - *thinking_start_)
                       : std::nullopt;
        case Segment::answer:
            return current_ == Segment::answer && answer_start_ ? std::optional(position - *answer_start_)
                                                                : std::nullopt;
        case Segment::all:
            return position;
    }
    return std::nullopt;
}

}  // namespace tunvord::intervene
