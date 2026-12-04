#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "tunvord/server/api.hpp"

// The audit log: one JSON line per request, in one file per UTC day, hash-chained.
//
// Each line ends with the SHA-256 of the rest of it, and holds the hash of the line before, so an
// edited, missing or reordered line breaks the chain. The first line of a file is a header that
// links it to the file before. This detects corruption and accidental edits. It does not stop
// someone who rewrites the whole chain, and lines cut off the end of the newest file leave a chain
// that still checks: compare the reported last record with one noted elsewhere.
//
// After a crash the newest file may end in part of a line. It is left as it is, and the log goes on
// in a new file whose header records the torn bytes' size and hash.
namespace tunvord::server {

// How much of a request's text a record keeps.
enum class AuditText : std::uint8_t {
    none,    // scores and positions only
    cause,   // the cause span, for a monitor that acted
    prompt,  // the whole prompt too
};

struct AuditError {
    std::string message;
};

class AuditLog {
  public:
    using Clock = std::function<std::int64_t()>;  // milliseconds since 1970, UTC

    // Opens the log in `folder`, which no other process may have open, after checking its newest
    // file. `clock` is for tests.
    [[nodiscard]] static std::expected<std::unique_ptr<AuditLog>, AuditError> open(
        const std::filesystem::path& folder, Clock clock = {});
    AuditLog(const AuditLog&) = delete;
    AuditLog& operator=(const AuditLog&) = delete;
    AuditLog(AuditLog&&) = delete;
    AuditLog& operator=(AuditLog&&) = delete;
    ~AuditLog();

    // Adds one record, with its sequence number, time and hashes. After one failed write (a full
    // disk, say) every later call fails: the file's end is then unknown.
    [[nodiscard]] std::expected<void, AuditError> append(const Json& record);
    [[nodiscard]] bool failed() const noexcept;

  private:
    struct Impl;
    explicit AuditLog(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

struct AuditSummary {
    std::size_t files = 0;
    std::uint64_t records = 0;  // headers not counted
    std::uint64_t first_seq = 0;
    std::uint64_t last_seq = 0;
    std::string last_hash;
    bool torn_end = false;  // the newest file ends in part of a line
};

// Checks every file of a log. `partial` allows the oldest files to be gone.
[[nodiscard]] std::expected<AuditSummary, AuditError> verify_audit(const std::filesystem::path& folder,
                                                                   bool partial = false);

}  // namespace tunvord::server
