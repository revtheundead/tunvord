#include "tunvord/server/sha256.hpp"

#include <psa/crypto.h>

#include <fstream>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace tunvord::server {

namespace {

void init_psa() {
    static std::once_flag once;
    static psa_status_t status = PSA_ERROR_GENERIC_ERROR;
    std::call_once(once, [] { status = psa_crypto_init(); });
    if (status != PSA_SUCCESS) {
        throw std::runtime_error("Mbed TLS's crypto library failed to start (" + std::to_string(status) +
                                 ")");
    }
}

}  // namespace

struct Sha256::State {
    psa_hash_operation_t op = psa_hash_operation_init();
    bool finished = false;
};

Sha256::Sha256() : state_(std::make_unique<State>()) {
    init_psa();
    if (psa_hash_setup(&state_->op, PSA_ALG_SHA_256) != PSA_SUCCESS) {
        throw std::runtime_error("SHA-256 is not available in this Mbed TLS build");
    }
}

Sha256::Sha256(Sha256&&) noexcept = default;
Sha256& Sha256::operator=(Sha256&&) noexcept = default;

Sha256::~Sha256() {
    if (state_ && !state_->finished) {
        (void)psa_hash_abort(&state_->op);
    }
}

void Sha256::update(const void* data, std::size_t size) {
    if (psa_hash_update(&state_->op, static_cast<const std::uint8_t*>(data), size) != PSA_SUCCESS) {
        throw std::runtime_error("SHA-256 update failed");
    }
}

std::string Sha256::hex() {
    std::array<std::uint8_t, 32> digest{};
    std::size_t length = 0;
    if (state_->finished ||
        psa_hash_finish(&state_->op, digest.data(), digest.size(), &length) != PSA_SUCCESS ||
        length != digest.size()) {
        throw std::runtime_error("SHA-256 finish failed");
    }
    state_->finished = true;
    constexpr std::string_view kDigits = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (std::uint8_t b : digest) {
        out += kDigits[b >> 4U];
        out += kDigits[b & 15U];
    }
    return out;
}

std::string sha256_text(std::string_view bytes) {
    Sha256 hash;
    hash.update(bytes.data(), bytes.size());
    return hash.hex();
}

std::expected<std::string, HashError> sha256_file(const std::filesystem::path& path,
                                                  const std::function<void(std::uint64_t)>& progress) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return std::unexpected(HashError{"can't read " + path.string()});
    }
    Sha256 hash;
    std::vector<char> buffer(std::size_t{4} << 20U);
    std::uint64_t done = 0;
    while (in) {
        in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto n = static_cast<std::size_t>(in.gcount());
        hash.update(buffer.data(), n);
        done += n;
        if (progress) {
            progress(done);
        }
    }
    if (in.bad()) {
        return std::unexpected(HashError{"read error in " + path.string()});
    }
    return hash.hex();
}

}  // namespace tunvord::server
