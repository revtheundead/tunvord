#include "tunvord/monitor/probe.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <utility>

#include "tunvord/kernels/kernels.hpp"

namespace tunvord::monitor {

namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kManifestKey = "tunvord.probe";
constexpr int kSchemaVersion = 1;
constexpr std::size_t kMaxLayer = 1000;
constexpr std::size_t kMaxWindow = 4096;

std::unexpected<Error> fail(std::string message) { return std::unexpected(Error{std::move(message)}); }

// Reads a JSON object's fields, keeping the first error. A field left unread is an error too, so
// a misspelt or newer field is never silently ignored.
class Fields {
  public:
    Fields(const Json& json, std::string where) : json_(json), where_(std::move(where)) {}

    std::string text(const char* key) {
        const Json* v = take(key);
        if (v != nullptr && !v->is_string()) {
            error(key, "must be a string");
            return {};
        }
        return v == nullptr ? std::string() : v->get<std::string>();
    }
    std::size_t count(const char* key, std::size_t most) {
        const Json* v = take(key);
        if (v == nullptr) {
            return 0;
        }
        if (!v->is_number_unsigned() || v->get<std::uint64_t>() > most) {
            error(key, "must be a whole number up to " + std::to_string(most));
            return 0;
        }
        return v->get<std::size_t>();
    }
    double number(const char* key) {
        const Json* v = take(key);
        if (v == nullptr) {
            return 0;
        }
        if (!v->is_number() || !std::isfinite(v->get<double>())) {
            error(key, "must be a finite number");
            return 0;
        }
        return v->get<double>();
    }
    bool flag(const char* key) {
        const Json* v = take(key);
        if (v != nullptr && !v->is_boolean()) {
            error(key, "must be true or false");
            return false;
        }
        return v != nullptr && v->get<bool>();
    }
    // A field that may be left out; null counts as left out.
    const Json* optional_object(const char* key) {
        if (!json_.contains(key)) {
            taken_.emplace_back(key);
            return nullptr;
        }
        return object(key);
    }
    const Json* object(const char* key) {
        const Json* v = take(key);
        if (v != nullptr && !v->is_object() && !v->is_null()) {
            error(key, "must be an object or null");
            return nullptr;
        }
        return v == nullptr || v->is_null() ? nullptr : v;
    }
    std::string finish() {
        for (const auto& [key, value] : json_.items()) {
            if (std::ranges::find(taken_, key) == taken_.end()) {
                error(key, "isn't a known field");
            }
        }
        return error_;
    }

  private:
    const Json* take(const std::string& key) {
        taken_.push_back(key);
        const auto it = json_.find(key);
        if (it == json_.end()) {
            error(key, "is missing");
            return nullptr;
        }
        return &*it;
    }
    void error(const std::string& key, const std::string& what) {
        if (error_.empty()) {
            error_ = where_ + key + " " + what;
        }
    }

    const Json& json_;
    std::string where_;
    std::vector<std::string> taken_;
    std::string error_;
};

std::expected<Calibration, Error> read_calibration(const Json& json) {
    constexpr std::size_t kMost = std::size_t{1} << 40U;
    Fields f(json, "calibration.");
    Calibration c;
    c.threshold = f.number("threshold");
    c.target_fpr = f.number("target_fpr");
    c.benign = f.count("benign", kMost);
    c.benign_above = f.count("benign_above", kMost);
    c.attacks = f.count("attacks", kMost);
    c.method = f.text("method");
    c.data_sha256 = f.text("data_sha256");
    c.model_sha256 = f.text("model_sha256");
    c.enable_thinking = f.flag("enable_thinking");
    const Json* other = f.optional_object("other_mode");
    if (auto e = f.finish(); !e.empty()) {
        return fail(std::move(e));
    }
    if (other != nullptr) {
        Fields o(*other, "calibration.other_mode.");
        OtherMode m;
        m.enable_thinking = o.flag("enable_thinking");
        m.benign = o.count("benign", kMost);
        m.benign_above = o.count("benign_above", kMost);
        m.fpr_upper = o.number("fpr_upper");
        m.attacks = o.count("attacks", kMost);
        m.detected = o.count("detected", kMost);
        m.tpr_lower = o.number("tpr_lower");
        m.rule = o.text("rule");
        m.data_sha256 = o.text("data_sha256");
        m.serves = o.flag("serves");
        if (auto e = o.finish(); !e.empty()) {
            return fail(std::move(e));
        }
        if (m.enable_thinking == c.enable_thinking) {
            return fail("calibration.other_mode.enable_thinking must be the other mode");
        }
        c.other_mode = std::move(m);
    }
    return c;
}

}  // namespace

std::expected<Probe, Error> Probe::parse(std::span<const std::byte> bytes) {
    auto file = observe::SafeTensors::parse(bytes);
    if (!file) {
        return std::unexpected(file.error());
    }
    const auto manifest = file->metadata.find(kManifestKey);
    if (manifest == file->metadata.end()) {
        return fail("not a probe file: no " + std::string(kManifestKey) + " manifest");
    }
    const Json json = Json::parse(manifest->second, nullptr, /*allow_exceptions=*/false);
    if (!json.is_object()) {
        return fail("the probe manifest isn't a JSON object");
    }
    Fields f(json, "");
    if (f.count("schema_version", 1000) != kSchemaVersion) {
        return fail("the probe manifest's schema_version isn't " + std::to_string(kSchemaVersion));
    }
    Probe p;
    p.name = f.text("name");
    p.layer = f.count("layer", kMaxLayer);
    p.window = f.count("window", kMaxWindow);
    p.skip = f.count("skip", kMaxWindow);
    const std::string pooling = f.text("pooling");
    p.base_model = f.text("base_model");
    p.sha256 = f.text("scorer_sha256");
    (void)f.object("training");  // recorded for people; nothing the engine uses
    const Json* calibration = f.object("calibration");
    if (auto e = f.finish(); !e.empty()) {
        return fail("the probe manifest's " + e);
    }
    if (pooling == "window_max") {
        p.pooling = Pooling::window_max;
    } else if (pooling == "last_token") {
        p.pooling = Pooling::last_token;
    } else {
        return fail("the probe's pooling must be window_max or last_token");
    }
    if (p.window == 0 || (p.pooling == Pooling::last_token && p.window != 1)) {
        return fail("the probe's window must be at least 1, and exactly 1 for last_token");
    }
    if (calibration != nullptr) {
        auto c = read_calibration(*calibration);
        if (!c) {
            return fail("the probe manifest's " + c.error().message);
        }
        p.calibration = std::move(*c);
    }

    const auto weights = file->tensors.find("weights");
    const auto bias = file->tensors.find("bias");
    if (weights == file->tensors.end() || bias == file->tensors.end() || weights->second.shape.size() != 1) {
        return fail("a probe file needs a one-dimensional weights tensor and a bias tensor");
    }
    auto w = weights->second.floats();
    auto b = bias->second.floats();
    if (!w || !b) {
        return std::unexpected(w ? b.error() : w.error());
    }
    if (w->empty() || b->size() != 1 || !std::isfinite(b->front()) ||
        !std::ranges::all_of(*w, [](float x) { return std::isfinite(x); })) {
        return fail("the probe's weights and its one bias must be finite");
    }
    p.weights = std::move(*w);
    p.bias = b->front();
    return p;
}

std::expected<Probe, Error> Probe::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return fail("can't open " + path.string());
    }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto p = parse(std::as_bytes(std::span(text)));
    if (!p) {
        return fail(path.string() + ": " + p.error().message);
    }
    return p;
}

void ProbeScorer::residual(std::size_t /*layer*/, std::size_t position, std::span<const float> values) {
    if (position < probe_->skip) {
        return;
    }
    values_.push_back(kernels::dot(probe_->weights, values) + probe_->bias);
}

void ProbeScorer::rollback(std::size_t position) {
    const std::size_t keep = position < probe_->skip ? 0 : position - probe_->skip;
    values_.resize(std::min(values_.size(), keep));
}

std::optional<Score> ProbeScorer::score() const {
    const std::size_t n = values_.size();
    if (n == 0) {
        return std::nullopt;
    }
    if (probe_->pooling == Pooling::last_token) {
        return Score{values_.back(), probe_->skip + n - 1, probe_->skip + n};
    }
    const std::size_t w = std::min(probe_->window, n);
    Score best;
    for (std::size_t start = 0; start + w <= n; ++start) {
        float sum = 0;
        for (std::size_t i = start; i < start + w; ++i) {
            sum += values_[i];
        }
        const float mean = sum / static_cast<float>(w);
        if (start == 0 || mean > best.value) {
            best = {mean, probe_->skip + start, probe_->skip + start + w};
        }
    }
    return best;
}

std::optional<Reading> read(const ProbeScorer& scorer, const std::string& model_sha256,
                            std::optional<bool> enable_thinking) {
    const auto score = scorer.score();
    if (!score) {
        return std::nullopt;
    }
    Reading r{scorer.probe().name, *score, std::nullopt, false, scorer.probe().layer,
              scorer.probe().skip, {}};
    r.values.assign(scorer.values().begin(), scorer.values().end());
    const auto& c = scorer.probe().calibration;
    if (c && c->model_sha256 == model_sha256 && c->decides(enable_thinking)) {
        r.threshold = c->threshold;
        r.flagged = static_cast<double>(score->value) > c->threshold;
    }
    return r;
}

}  // namespace tunvord::monitor
