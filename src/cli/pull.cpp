#include "tunvord/cli/pull.hpp"

#include <httplib.h>

#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>

#include "tunvord/server/sha256.hpp"
#include "tunvord/version.hpp"

namespace tunvord::cli {

namespace fs = std::filesystem;

fs::path models_dir() {
    if (const char* dir = std::getenv("TUNVORD_MODELS"); dir != nullptr && *dir != '\0') {
        return dir;
    }
    if (const char* cache = std::getenv("XDG_CACHE_HOME"); cache != nullptr && *cache != '\0') {
        return fs::path(cache) / "tunvord" / "models";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        return fs::path(home) / ".cache" / "tunvord" / "models";
    }
    return fs::path("models");
}

fs::path model_path(const fs::path& dir, const CatalogEntry& entry) {
    return dir / (std::string(entry.name) + ".gguf");
}

std::string damaged_message(const fs::path& file, const CatalogEntry& entry) {
    return file.string() + " doesn't match " + std::string(entry.name) +
           "'s pin: the file is damaged. Delete it and run tunvord pull " + std::string(entry.name) +
           " again";
}

std::optional<std::string> quick_check(const fs::path& file, const CatalogEntry& entry) {
    std::error_code ec;
    const auto size = fs::file_size(file, ec);
    if (ec) {
        return "can't read " + file.string();
    }
    if (size != entry.size) {
        return file.string() + " is " + std::to_string(size) + " bytes; " + std::string(entry.name) +
               "'s pin says " + std::to_string(entry.size) + ". Delete it and run tunvord pull " +
               std::string(entry.name) + " again";
    }
    if (entry.sample_sha256.empty()) {
        return std::nullopt;
    }
    auto digest = server::sample_sha256_file(file);
    if (!digest) {
        return digest.error().message;
    }
    if (*digest != entry.sample_sha256) {
        return damaged_message(file, entry);
    }
    return std::nullopt;
}

std::expected<fs::path, PullError> pull(const CatalogEntry& entry, const PullOptions& options) {
    auto fail = [](std::string m) { return std::unexpected(PullError{std::move(m)}); };
    std::error_code ec;
    fs::create_directories(options.dir, ec);
    if (ec) {
        return fail("can't create " + options.dir.string() + ": " + ec.message());
    }
    fs::path final_path = model_path(options.dir, entry);
    const fs::path part = final_path.string() + ".part";

    // A file under its final name was checked when it was downloaded; check it again anyway,
    // since the disk may have changed it.
    if (fs::exists(final_path)) {
        if (fs::file_size(final_path) == entry.size) {
            auto digest = server::sha256_file(final_path, [&](std::uint64_t done) {
                if (options.progress) {
                    options.progress(done, entry.size);
                }
            });
            if (digest && *digest == entry.sha256) {
                return final_path;
            }
        }
        return fail(final_path.string() + " is there but doesn't match its pin; delete it and pull again");
    }

    // Resume: hash what an earlier attempt left, then ask for the rest.
    server::Sha256 hash;
    std::uint64_t have = fs::exists(part) ? fs::file_size(part) : 0;
    if (have > entry.size) {
        fs::remove(part, ec);
        have = 0;
    }
    if (have > 0) {
        std::ifstream in(part, std::ios::binary);
        std::vector<char> buffer(std::size_t{4} << 20U);
        std::uint64_t left = have;
        while (left > 0 && in) {
            in.read(buffer.data(),
                    static_cast<std::streamsize>(std::min<std::uint64_t>(left, buffer.size())));
            const auto n = static_cast<std::size_t>(in.gcount());
            hash.update(buffer.data(), n);
            left -= n;
        }
        if (left != 0) {
            return fail("can't read " + part.string());
        }
    }
    std::ofstream out(part, std::ios::binary | std::ios::app);
    if (!out) {
        return fail("can't write " + part.string());
    }

    httplib::Client client(options.base_url);
    client.set_follow_location(true);  // Hugging Face redirects file downloads to its CDN
    client.set_connection_timeout(30);
    client.set_read_timeout(60);
    if (!options.ca_file.empty()) {
        client.set_ca_cert_path(options.ca_file);
    }
    httplib::Headers headers = {{"User-Agent", "tunvord/" + std::string(version)}};
    if (have > 0) {
        headers.emplace("Range", "bytes=" + std::to_string(have) + "-");
    }
    const std::string path = "/" + std::string(entry.repo) + "/resolve/" + std::string(entry.revision) + "/" +
                             std::string(entry.file);
    std::uint64_t got = have;
    bool restart = false;
    std::string problem;
    auto result = client.Get(
        path, headers,
        [&](const httplib::Response& response) {
            if (have > 0 && response.status == 200) {
                restart = true;  // the server sent the whole file, not the rest
            } else if (response.status != 200 && response.status != 206) {
                problem = "the server answered " + std::to_string(response.status);
                return false;
            }
            return true;
        },
        [&](const char* data, std::size_t n) {
            if (restart) {
                out.close();
                out.open(part, std::ios::binary | std::ios::trunc);
                hash = server::Sha256();
                got = 0;
                restart = false;
                have = 0;
            }
            out.write(data, static_cast<std::streamsize>(n));
            hash.update(data, n);
            got += n;
            if (got > entry.size) {
                problem = "the download is longer than the pinned " + std::to_string(entry.size) + " bytes";
                return false;
            }
            if (options.progress) {
                options.progress(got, entry.size);
            }
            return static_cast<bool>(out);
        });
    out.close();
    if (!problem.empty()) {
        return fail(problem);
    }
    if (!result) {
        return fail("the download stopped (" + httplib::to_string(result.error()) +
                    "); run pull again to resume");
    }
    if (!out) {
        return fail("writing " + part.string() + " failed");
    }
    if (got != entry.size) {
        return fail("the download stopped at " + std::to_string(got) + " of " + std::to_string(entry.size) +
                    " bytes; run pull again to resume");
    }
    if (const std::string digest = hash.hex(); digest != entry.sha256) {
        fs::remove(part, ec);
        return fail("the downloaded file's SHA-256 is " + digest + ", not the pinned " +
                    std::string(entry.sha256) + "; it was deleted");
    }
    fs::rename(part, final_path, ec);
    if (ec) {
        return fail("can't rename " + part.string() + ": " + ec.message());
    }
    return final_path;
}

}  // namespace tunvord::cli
