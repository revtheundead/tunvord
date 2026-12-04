#include "tunvord/server/audit.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <ctime>
#include <format>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string_view>
#include <system_error>
#include <utility>

#include "tunvord/server/sha256.hpp"

namespace tunvord::server {

namespace fs = std::filesystem;

namespace {

constexpr std::string_view kHashKey = ",\"hash\":\"";
constexpr std::size_t kHashSuffix = 9 + 64 + 2;  // ,"hash":"<64 hex digits>"}
const char* const kZeros = "0000000000000000000000000000000000000000000000000000000000000000";

std::unexpected<AuditError> fail(std::string message) {
    return std::unexpected(AuditError{std::move(message)});
}

// The hash is over the line's own bytes without it, so checking needs no canonical JSON.
std::string seal(const Json& record, std::string& hash) {
    std::string line = dump(record);
    hash = sha256_text(line);
    line.pop_back();
    line += kHashKey;
    line += hash;
    line += "\"}\n";
    return line;
}

struct FileName {
    std::string day;
    unsigned part = 0;
    fs::path path;
};

// audit-YYYY-MM-DD.jsonl, or audit-YYYY-MM-DD.N.jsonl from the day's second file on.
std::optional<FileName> parse_name(const fs::path& path) {
    const std::string name = path.filename().string();
    if (!name.starts_with("audit-") || !name.ends_with(".jsonl") || name.size() < 22) {
        return std::nullopt;
    }
    FileName f{name.substr(6, 10), 1, path};
    for (std::size_t i = 0; i < f.day.size(); ++i) {
        const bool dash = i == 4 || i == 7;
        if (dash ? f.day[i] != '-' : (f.day[i] < '0' || f.day[i] > '9')) {
            return std::nullopt;
        }
    }
    const std::string rest = name.substr(16, name.size() - 16 - 6);
    if (!rest.empty()) {
        if (rest.size() < 2 || rest.size() > 6 || rest[0] != '.') {
            return std::nullopt;
        }
        f.part = 0;
        for (const char c : rest.substr(1)) {
            if (c < '0' || c > '9') {
                return std::nullopt;
            }
            f.part = f.part * 10 + static_cast<unsigned>(c - '0');
        }
        if (f.part < 2) {
            return std::nullopt;
        }
    }
    return f;
}

std::expected<std::vector<FileName>, AuditError> list_files(const fs::path& folder) {
    std::vector<FileName> out;
    std::error_code ec;
    for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
        if (auto f = parse_name(it->path())) {
            out.push_back(std::move(*f));
        }
    }
    if (ec) {
        return fail("can't read " + folder.string() + ": " + ec.message());
    }
    std::ranges::sort(
        out, [](const auto& a, const auto& b) { return std::tie(a.day, a.part) < std::tie(b.day, b.part); });
    return out;
}

struct FileState {
    std::uint64_t first_seq = 0;
    std::uint64_t last_seq = 0;
    std::uint64_t records = 0;
    std::string first_prev;
    std::string last_hash;
    Json header;
    std::uint64_t torn_bytes = 0;
    std::string torn_sha256;
};

// Checks one file's own chain.
std::expected<FileState, AuditError> check_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return fail("can't read " + path.string());
    }
    FileState state;
    std::string line;
    for (std::size_t number = 1; std::getline(in, line); ++number) {
        const std::string where = path.filename().string() + " line " + std::to_string(number) + ": ";
        if (in.eof()) {  // no newline at the end
            state.torn_bytes = line.size();
            state.torn_sha256 = sha256_text(line);
            break;
        }
        if (line.size() <= kHashSuffix ||
            std::string_view(line).substr(line.size() - kHashSuffix, kHashKey.size()) != kHashKey ||
            !line.ends_with("\"}")) {
            return fail(where + "doesn't end in a hash");
        }
        const std::string hash = line.substr(line.size() - 66, 64);
        std::string content = line.substr(0, line.size() - kHashSuffix);
        content += '}';
        if (sha256_text(content) != hash) {
            return fail(where + "its hash doesn't match its content");
        }
        const Json record = Json::parse(content, nullptr, false);
        if (!record.is_object() || !record.contains("seq") || !record["seq"].is_number_unsigned() ||
            !record.contains("prev") || !record["prev"].is_string() || !record.contains("type") ||
            !record["type"].is_string()) {
            return fail(where + "isn't an audit record");
        }
        const auto seq = record["seq"].get<std::uint64_t>();
        const auto prev = record["prev"].get<std::string>();
        const bool is_header = record["type"] == "file";
        if (is_header != (number == 1)) {
            return fail(where + (is_header ? "a second header" : "the file doesn't start with a header"));
        }
        if (number == 1) {
            state.first_seq = seq;
            state.first_prev = prev;
            state.header = record;
        } else {
            if (prev != state.last_hash || seq != state.last_seq + 1) {
                return fail(where + "doesn't follow the line before it");
            }
            ++state.records;
        }
        state.last_seq = seq;
        state.last_hash = hash;
    }
    if (in.bad()) {
        return fail("can't read " + path.string());
    }
    return state;
}

std::int64_t system_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string utc(std::int64_t ms) {
    const std::chrono::sys_time<std::chrono::milliseconds> t{std::chrono::milliseconds(ms)};
    return std::format("{:%FT%T}Z", t);
}

}  // namespace

struct AuditLog::Impl {
    fs::path folder;
    Clock clock;
    int lock = -1;
    int out = -1;
    std::mutex mutex;
    std::atomic<bool> broken{false};
    std::string day;  // of the open file
    unsigned part = 1;
    std::uint64_t next_seq = 0;
    std::string last_hash = kZeros;
    std::string last_file;
    Json torn = nullptr;

    Impl(fs::path f, Clock c) : folder(std::move(f)), clock(std::move(c)) {}
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;
    ~Impl() {
        shut();
        if (lock >= 0) {
            (void)::close(lock);
        }
    }

    void shut() {
        if (out >= 0) {
            (void)::fsync(out);
            (void)::close(out);
            out = -1;
        }
    }

    std::expected<void, AuditError> write(const std::string& line) const {
        std::size_t done = 0;
        while (done < line.size()) {
            const auto n = ::write(out, line.data() + done, line.size() - done);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return fail("can't write the audit log: " + std::generic_category().message(errno));
            }
            done += static_cast<std::size_t>(n);
        }
        return {};
    }

    std::expected<void, AuditError> line(const Json& record) {
        std::string hash;
        auto ok = write(seal(record, hash));
        if (ok) {
            last_hash = hash;
            ++next_seq;
        }
        return ok;
    }

    // Opens `today`'s next file and writes its header.
    std::expected<void, AuditError> start_file(const std::string& today, unsigned number, std::int64_t ms) {
        shut();
        const std::string name = number == 1 ? std::format("audit-{}.jsonl", today)
                                             : std::format("audit-{}.{}.jsonl", today, number);
        const fs::path path = folder / name;
        out = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_APPEND | O_CLOEXEC, 0600);
        if (out < 0) {
            return fail("can't create " + path.string() + ": " + std::generic_category().message(errno));
        }
        Json header = {{"seq", next_seq}, {"time", utc(ms)}, {"prev", last_hash},
                       {"type", "file"},  {"format", 1},     {"previous_file", last_file}};
        if (!torn.is_null()) {
            header["previous_torn"] = std::exchange(torn, nullptr);
        }
        day = today;
        part = number;
        last_file = name;
        return line(header);
    }
};

AuditLog::AuditLog(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
AuditLog::~AuditLog() = default;

std::expected<std::unique_ptr<AuditLog>, AuditError> AuditLog::open(const fs::path& folder, Clock clock) {
    std::error_code ec;
    fs::create_directories(folder, ec);
    if (ec) {
        return fail("can't create " + folder.string() + ": " + ec.message());
    }
    auto impl = std::make_unique<Impl>(folder, clock ? std::move(clock) : Clock(system_ms));
    const fs::path lock = folder / ".lock";
    impl->lock = ::open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (impl->lock < 0 || ::flock(impl->lock, LOCK_EX | LOCK_NB) != 0) {
        return fail("can't lock " + folder.string() + ": another server may be using this audit log");
    }
    auto files = list_files(folder);
    if (!files) {
        return std::unexpected(files.error());
    }
    if (!files->empty()) {
        const FileName& newest = files->back();
        auto state = check_file(newest.path);
        if (!state) {
            return fail(state.error().message +
                        " (the audit log is damaged; move it away to start a new one)");
        }
        impl->day = newest.day;
        impl->part = newest.part;
        impl->last_file = newest.path.filename().string();
        if (state->last_hash.empty()) {
            // Not even a whole header: the chain can't go on from here.
            return fail(newest.path.string() + " has no complete record; move it away to go on");
        }
        impl->next_seq = state->last_seq + 1;
        impl->last_hash = state->last_hash;
        if (state->torn_bytes != 0) {
            impl->torn = {{"bytes", state->torn_bytes}, {"sha256", state->torn_sha256}};
            auto ok = impl->start_file(newest.day, newest.part + 1, impl->clock());
            if (!ok) {
                return std::unexpected(ok.error());
            }
        } else {
            impl->out = ::open(newest.path.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
            if (impl->out < 0) {
                return fail("can't open " + newest.path.string() + ": " +
                            std::generic_category().message(errno));
            }
        }
    }
    return std::unique_ptr<AuditLog>(new AuditLog(std::move(impl)));
}

std::expected<void, AuditError> AuditLog::append(const Json& record) {
    Impl& d = *impl_;
    const std::scoped_lock lock(d.mutex);
    if (d.broken.load()) {
        return fail("an earlier write to the audit log failed");
    }
    const std::int64_t ms = d.clock();
    const std::string today = utc(ms).substr(0, 10);
    std::expected<void, AuditError> ok;
    // A clock that goes back keeps writing the newest file: files stay in order.
    if (d.out < 0 || today > d.day) {
        ok = d.start_file(today, 1, ms);
    }
    if (ok) {
        Json full = {{"seq", d.next_seq}, {"time", utc(ms)}, {"prev", d.last_hash}, {"type", "request"}};
        full.update(record);
        ok = d.line(full);
    }
    if (!ok) {
        d.broken = true;
    }
    return ok;
}

bool AuditLog::failed() const noexcept { return impl_->broken.load(); }

std::expected<AuditSummary, AuditError> verify_audit(const fs::path& folder, bool partial) {
    auto files = list_files(folder);
    if (!files) {
        return std::unexpected(files.error());
    }
    if (files->empty()) {
        return fail("no audit files in " + folder.string());
    }
    AuditSummary sum;
    FileState before;
    for (const FileName& f : *files) {
        auto state = check_file(f.path);
        if (!state) {
            return std::unexpected(state.error());
        }
        const std::string name = f.path.filename().string();
        if (state->last_hash.empty()) {
            return fail(name + ": no complete record");
        }
        const Json torn = state->header.value("previous_torn", Json(nullptr));
        if (sum.files == 0) {
            if (!partial && (state->first_seq != 0 || state->first_prev != kZeros)) {
                return fail(name + ": the log starts at record " + std::to_string(state->first_seq) +
                            ", so earlier files are missing");
            }
            sum.first_seq = state->first_seq;
        } else {
            if (state->first_prev != before.last_hash || state->first_seq != before.last_seq + 1) {
                return fail(name + ": doesn't follow the file before it");
            }
            const Json expected = before.torn_bytes == 0
                                      ? Json(nullptr)
                                      : Json({{"bytes", before.torn_bytes}, {"sha256", before.torn_sha256}});
            if (torn != expected) {
                return fail(name + ": the end of the file before it isn't as this file's header says");
            }
        }
        ++sum.files;
        sum.records += state->records;
        sum.last_seq = state->last_seq;
        sum.last_hash = state->last_hash;
        before = std::move(*state);
    }
    sum.torn_end = before.torn_bytes != 0;
    return sum;
}

}  // namespace tunvord::server
