#include "tunvord/cli/offline.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "flags.hpp"
#include "tunvord/cli/catalog.hpp"
#include "tunvord/cli/pull.hpp"
#include "tunvord/kernels/kernels.hpp"
#include "tunvord/model/prompt.hpp"
#include "tunvord/monitor/probe.hpp"
#include "tunvord/observe/observe.hpp"
#include "tunvord/runtime/cpu.hpp"
#include "tunvord/runtime/engine.hpp"
#include "tunvord/server/sha256.hpp"
#include "tunvord/version.hpp"

namespace tunvord::cli {

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;
using runtime::Engine;

constexpr std::string_view kCaptureHelp =
    R"(Usage: tunvord capture --model FILE|NAME --layers L,L,... --input FILE.jsonl --output DIR [options]

Runs each prompt through the model and writes the residual stream after the chosen layers, for
every token, as safetensors shards with a manifest.json. Nothing is generated.

Each input line is a JSON object with an "id" and either "text" (one user message) or "messages".
Other keys, such as "label", are copied to the manifest.

  --layers L,L,...   layers to keep, counted from 0
  --shard-mib N      start a new shard after this much (default 512)
)";

constexpr std::string_view kScoreHelp =
    R"(Usage: tunvord score --model FILE|NAME --probe FILE --input FILE.jsonl --output FILE.jsonl [options]

Runs each prompt through the model and writes the probe's score. Nothing is generated.

The output's first line is {"metadata": {...}}, the serving config. Each other line has the
input's "id" and "label", the "score", the number of "tokens", the "cause" (the token span the
score came from) and, when the probe is calibrated for this model file, "flagged".
)";

constexpr std::string_view kCommonHelp = R"(
Options for both:
  --models-dir DIR         where pulled models are
  --thinking on|off        how the chat template renders the prompt (default off)
  --ctx-size N             the longest prompt, in tokens (default 4096)
  --kv-type f16|f32        KV cache precision (default f16)
  --threads N              compute threads (default: physical cores)
  --isa NAME               scalar, avx2, neon or neon-dot kernels; the results are the same bits
  --engine-version TEXT    what to record as engine_version (default: this build's version)
)";

int fail(const std::string& message) {
    (void)std::fprintf(stderr, "tunvord: %s\n", message.c_str());
    return 1;
}

struct Example {
    Json row;  // without text and messages
    std::vector<std::int32_t> tokens;
};

struct Options {
    fs::path model;
    const CatalogEntry* pinned = nullptr;  // when --model named a pulled model
    runtime::EngineOptions engine;
    bool thinking = false;
    std::string engine_version;
    std::string input;
    std::string output;
};

std::expected<fs::path, std::string> find_model_file(const std::string& arg, const fs::path& dir,
                                                     const CatalogEntry*& pinned) {
    pinned = nullptr;
    if (fs::exists(arg)) {
        return fs::path(arg);
    }
    const CatalogEntry* entry = find_model(arg);
    if (entry == nullptr) {
        return std::unexpected(arg + " is neither a file nor a model name (tunvord models lists them)");
    }
    fs::path path = model_path(dir, *entry);
    if (!fs::exists(path)) {
        return std::unexpected(arg + " isn't downloaded yet: run tunvord pull " + arg);
    }
    pinned = entry;
    return path;
}

// The options both commands take, or the usage error.
std::expected<Options, std::string> read_options(const Flags& flags) {
    Options o;
    for (const char* needed : {"--model", "--input", "--output"}) {
        if (!flags.get(needed)) {
            return std::unexpected(std::string(needed) + " is required");
        }
    }
    auto model = find_model_file(flags.get("--model").value_or(""),
                                 flags.get("--models-dir").value_or(models_dir().string()), o.pinned);
    if (!model) {
        return std::unexpected(model.error());
    }
    o.model = std::move(*model);
    o.input = flags.get("--input").value_or("");
    o.output = flags.get("--output").value_or("");
    o.engine_version = flags.get("--engine-version").value_or(std::string(version));
    const runtime::ThreadDefault detected = runtime::default_threads();
    o.engine.threads = detected.threads;
    o.engine.spin = !detected.quota;
    o.engine.max_streams = 1;
    o.engine.request_timeout = std::chrono::hours(24);
    for (auto [name, out] : std::initializer_list<std::pair<const char*, std::size_t*>>{
             {"--ctx-size", &o.engine.context}, {"--threads", &o.engine.threads}}) {
        if (auto v = flags.get(name)) {
            auto n = to_size(*v);
            if (!n || *n == 0) {
                return std::unexpected(std::string(name) + " must be a positive whole number");
            }
            *out = *n;
        }
    }
    const std::string thinking = flags.get("--thinking").value_or("off");
    if (thinking != "on" && thinking != "off") {
        return std::unexpected("--thinking must be on or off");
    }
    o.thinking = thinking == "on";
    const std::string kv = flags.get("--kv-type").value_or("f16");
    if (kv != "f16" && kv != "f32") {
        return std::unexpected("--kv-type must be f16 or f32");
    }
    o.engine.kv_type = kv == "f32" ? model::KvType::f32 : model::KvType::f16;
    if (auto isa = flags.get("--isa")) {
        bool chosen = false;
        for (const auto candidate :
             {kernels::Isa::scalar, kernels::Isa::avx2, kernels::Isa::neon, kernels::Isa::neon_dot}) {
            chosen = chosen || (*isa == kernels::isa_name(candidate) && kernels::set_isa(candidate));
        }
        if (!chosen) {
            return std::unexpected("--isa " + *isa + " isn't one this CPU has");
        }
    }
    return o;
}

// Reads the prompts and renders each with the model's own chat template.
std::expected<std::vector<Example>, std::string> read_examples(const Engine& engine, const Options& o) {
    std::ifstream in(o.input);
    if (!in) {
        return std::unexpected("can't open " + o.input);
    }
    if (engine.chat_template() == nullptr) {
        return std::unexpected("this model has no chat template");
    }
    std::vector<Example> out;
    std::string line;
    for (std::size_t number = 1; std::getline(in, line); ++number) {
        const std::string where = o.input + " line " + std::to_string(number) + ": ";
        Json row = Json::parse(line, nullptr, /*allow_exceptions=*/false);
        if (!row.is_object() || !row.contains("id")) {
            return std::unexpected(where + "expected a JSON object with an id");
        }
        Json messages;
        if (row.contains("text") && row["text"].is_string()) {
            messages = Json::array({{{"role", "user"}, {"content", row["text"]}}});
        } else if (row.contains("messages") && row["messages"].is_array()) {
            messages = row["messages"];
        } else {
            return std::unexpected(where + "expected text or messages");
        }
        chat::Inputs inputs;
        inputs.set("messages", messages);
        inputs.set("add_generation_prompt", true);
        inputs.set("enable_thinking", o.thinking);
        auto rendered = engine.chat_template()->render(inputs);
        if (!rendered) {
            return std::unexpected(where + rendered.error().message);
        }
        auto tokens = model::encode_prompt(engine.tokenizer(), *rendered);
        if (!tokens) {
            return std::unexpected(where + tokens.error().message);
        }
        row.erase("text");
        row.erase("messages");
        out.push_back({std::move(row), std::move(*tokens)});
    }
    return out;
}

// Runs the first `layers` layers only, as many as what reads the hidden states needs.
std::expected<runtime::Finish, std::string> run_prompt(Engine& engine, const Options& o, const Example& e,
                                                       std::shared_ptr<observe::Consumer> consumer,
                                                       std::size_t layers) {
    runtime::Request request;
    request.prompt = e.tokens;
    request.max_tokens = 1;
    request.prompt_only = true;
    request.layers = layers;
    request.enable_thinking = o.thinking;
    request.consumer = std::move(consumer);
    auto job = engine.submit(std::move(request));
    if (!job) {
        return std::unexpected(e.row["id"].dump() + ": " + job.error().message);
    }
    for (;;) {
        auto event = (*job)->next(std::chrono::hours(24));
        if (!event) {
            return std::unexpected(e.row["id"].dump() + ": no answer from the engine");
        }
        if (auto* f = std::get_if<runtime::Finish>(&*event)) {
            if (f->reason != runtime::FinishReason::stop) {
                return std::unexpected(e.row["id"].dump() + ": " + std::string(to_string(f->reason)) + " " +
                                       f->message);
            }
            return std::move(*f);
        }
    }
}

// The serving config, in the keys a gate compares.
Json metadata(const Engine& engine, const Options& o, const std::string& model_sha256) {
    return {{"model", engine.name()},
            {"revision", model_sha256},
            {"engine", "tunvord"},
            {"engine_version", o.engine_version},
            {"isa", kernels::isa_name(kernels::active_isa())},
            {"threads", o.engine.threads},
            {"kv_cache_dtype", o.engine.kv_type == model::KvType::f32 ? "f32" : "f16"},
            {"batch_size", 1},
            {"enable_thinking", o.thinking},
            {"prefix_caching", false},
            {"deterministic", true}};
}

void progress(std::size_t done, std::size_t total, std::chrono::steady_clock::time_point start) {
    if (done % 100 == 0 || done == total) {
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
        (void)std::fprintf(stderr, "%zu of %zu prompts, %.0f s\n", done, total, took.count());
    }
}

bool write_text(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
    out.close();
    return static_cast<bool>(out);
}

int capture(const Flags& flags, Options o) {
    std::vector<std::size_t> layers;
    const std::string list = flags.get("--layers").value_or("");
    for (std::size_t at = 0; at <= list.size();) {
        const std::size_t comma = std::min(list.find(',', at), list.size());
        auto layer = to_size(list.substr(at, comma - at));
        if (!layer) {
            return usage_error("--layers must be whole numbers separated by commas", "capture");
        }
        layers.push_back(*layer);
        at = comma + 1;
    }
    std::ranges::sort(layers);
    if (std::ranges::adjacent_find(layers) != layers.end()) {
        return usage_error("--layers names a layer twice", "capture");
    }
    auto shard_mib = to_size(flags.get("--shard-mib").value_or("512"));
    if (!shard_mib || *shard_mib == 0) {
        return usage_error("--shard-mib must be a positive whole number", "capture");
    }
    if (fs::exists(o.output) && !fs::is_empty(o.output)) {
        return fail(o.output + " isn't empty");
    }
    fs::create_directories(o.output);
    auto digest = server::sha256_file(o.model);
    if (!digest) {
        return fail(digest.error().message);
    }
    if (o.pinned != nullptr && *digest != o.pinned->sha256) {  // the full hash is here anyway
        return fail(damaged_message(o.model, *o.pinned));
    }
    auto engine = Engine::open(o.model.string(), o.engine);
    if (!engine) {
        return fail(engine.error().message);
    }
    const auto& config = (*engine)->config();
    if (layers.back() >= config.layers) {
        return usage_error("this model's layers are 0 to " + std::to_string(config.layers - 1), "capture");
    }
    auto examples = read_examples(**engine, o);
    if (!examples) {
        return fail(examples.error());
    }

    Json rows = Json::array();
    Json shards = Json::array();
    observe::SafeTensorsWriter writer;
    auto finish_shard = [&]() -> std::expected<void, std::string> {
        if (writer.empty()) {
            return {};
        }
        std::string name = std::to_string(shards.size());
        name = "shard-" + std::string(5 - std::min<std::size_t>(5, name.size()), '0') + name + ".safetensors";
        const fs::path path = fs::path(o.output) / name;
        if (auto ok = writer.finish(path); !ok) {
            return std::unexpected(ok.error().message);
        }
        auto hash = server::sha256_file(path);
        if (!hash) {
            return std::unexpected(hash.error().message);
        }
        shards.push_back({{"file", name}, {"sha256", *hash}});
        return {};
    };

    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < examples->size(); ++i) {
        const Example& e = (*examples)[i];
        auto residuals = std::make_shared<observe::ResidualCapture>(layers, config.hidden);
        if (auto f = run_prompt(**engine, o, e, residuals, layers.back() + 1); !f) {
            return fail(f.error());
        }
        const std::string prefix = std::to_string(i);
        writer.add(prefix + ".tokens", e.tokens, {e.tokens.size()});
        for (std::size_t l = 0; l < layers.size(); ++l) {
            writer.add(prefix + ".layer" + std::to_string(layers[l]), residuals->values(l),
                       {e.tokens.size(), config.hidden});
        }
        Json row = e.row;
        row["index"] = i;
        row["shard"] = shards.size();
        row["tokens"] = e.tokens.size();
        rows.push_back(std::move(row));
        if (writer.bytes() >= *shard_mib << 20U) {
            if (auto ok = finish_shard(); !ok) {
                return fail(ok.error());
            }
        }
        progress(i + 1, examples->size(), start);
    }
    if (auto ok = finish_shard(); !ok) {
        return fail(ok.error());
    }
    const Json manifest = {{"schema_version", 1},        {"serving", metadata(**engine, o, *digest)},
                           {"site", "hook_resid_post"},  {"layers", layers},
                           {"hidden", config.hidden},    {"shards", std::move(shards)},
                           {"examples", std::move(rows)}};
    if (!write_text(fs::path(o.output) / "manifest.json", manifest.dump(1) + "\n")) {
        return fail("couldn't write the manifest");
    }
    return 0;
}

int score(const Flags& flags, Options o) {
    const auto probe_path = flags.get("--probe");
    if (!probe_path) {
        return usage_error("--probe is required", "score");
    }
    auto probe = monitor::Probe::load(*probe_path);
    if (!probe) {
        return fail(probe.error().message);
    }
    const bool calibrated = probe->calibration.has_value();
    auto digest = server::sha256_file(o.model);
    if (!digest) {
        return fail(digest.error().message);
    }
    if (o.pinned != nullptr && *digest != o.pinned->sha256) {  // the full hash is here anyway
        return fail(damaged_message(o.model, *o.pinned));
    }
    const std::string scorer = probe->sha256;
    const std::string base_model = probe->base_model;
    const std::size_t layer = probe->layer;
    if (calibrated && !probe->calibration->decides(o.thinking)) {
        return fail("the probe is calibrated with thinking " +
                    std::string(probe->calibration->enable_thinking ? "on" : "off") +
                    "; it has no threshold for the other mode");
    }
    o.engine.probes = {std::make_shared<const monitor::Probe>(std::move(*probe))};
    o.engine.model_sha256 = *digest;
    auto engine = Engine::open(o.model.string(), o.engine);
    if (!engine) {
        return fail(engine.error().message);
    }
    auto examples = read_examples(**engine, o);
    if (!examples) {
        return fail(examples.error());
    }
    Json serving = metadata(**engine, o, *digest);
    serving["base_model"] = base_model;
    serving["scorer_sha256"] = scorer;
    serving["layer"] = layer;
    std::string text = Json{{"metadata", std::move(serving)}}.dump() + "\n";
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < examples->size(); ++i) {
        const Example& e = (*examples)[i];
        auto f = run_prompt(**engine, o, e, nullptr, layer + 1);
        if (!f) {
            return fail(f.error());
        }
        if (f->readings.empty() || !std::isfinite(f->readings.front().score.value)) {
            return fail(e.row["id"].dump() + ": no token was scored");
        }
        const monitor::Reading& r = f->readings.front();
        Json row = e.row;
        row["score"] = r.score.value;
        row["tokens"] = e.tokens.size();
        row["cause"] = {r.score.begin, r.score.end};
        if (r.threshold) {
            row["flagged"] = r.flagged;
        }
        text += row.dump() + "\n";
        progress(i + 1, examples->size(), start);
    }
    return write_text(o.output, text) ? 0 : fail("couldn't write " + o.output);
}

}  // namespace

int offline_command(std::string_view command, std::span<const std::string_view> args) {
    std::vector<std::string> valued{"--model",    "--models-dir",    "--input",   "--output",
                                    "--thinking", "--ctx-size",      "--kv-type", "--threads",
                                    "--isa",      "--engine-version"};
    const bool capturing = command == "capture";
    if (capturing) {
        valued.insert(valued.end(), {"--layers", "--shard-mib"});
    } else {
        valued.emplace_back("--probe");
    }
    auto flags = parse_flags(args, {"--help"}, valued);
    if (!flags) {
        return usage_error(flags.error(), command);
    }
    if (flags->has("--help")) {
        const std::string_view help = capturing ? kCaptureHelp : kScoreHelp;
        (void)std::fwrite(help.data(), 1, help.size(), stdout);
        (void)std::fwrite(kCommonHelp.data(), 1, kCommonHelp.size(), stdout);
        return 0;
    }
    if (!flags->positional.empty()) {
        return usage_error("unexpected argument " + flags->positional.front(), command);
    }
    auto options = read_options(*flags);
    if (!options) {
        return usage_error(options.error(), command);
    }
    // A damaged model gives wrong scores, not an error, so every load checks it (see quick_check).
    if (options->pinned != nullptr) {
        if (auto problem = quick_check(options->model, *options->pinned)) {
            return fail(*problem);
        }
    }
    return capturing ? capture(*flags, std::move(*options)) : score(*flags, std::move(*options));
}

}  // namespace tunvord::cli
