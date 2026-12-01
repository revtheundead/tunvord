#include "tunvord/tokenizer/tokenizer.hpp"

#include <array>
#include <cstdlib>
#include <functional>
#include <queue>
#include <unordered_map>
#include <utility>

#include "pcre2.h"
#include "utf8proc.h"

namespace tunvord::tokenizer {

namespace {

std::unexpected<Error> fail(std::string message) { return std::unexpected(Error{std::move(message)}); }

void append_utf8(std::string& out, char32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// GPT-2's byte-level alphabet: each byte stands for one printable character, so every token is
// readable text. Printable Latin-1 bytes stand for themselves; the rest take 256, 257, ... in order.
struct ByteAlphabet {
    std::array<std::string, 256> to_text;  // byte -> UTF-8 of its character
    std::array<int, 324> to_byte{};        // character -> byte, or -1

    ByteAlphabet() {
        to_byte.fill(-1);
        char32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool printable =
                (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            const char32_t cp = printable ? static_cast<char32_t>(b) : next++;
            append_utf8(to_text[static_cast<std::size_t>(b)], cp);
            to_byte[cp] = b;
        }
    }
};

const ByteAlphabet& alphabet() {
    static const ByteAlphabet a;
    return a;
}

// Qwen2's pre-tokenizer, from its tokenizer.json, with one change of spelling: Hugging Face runs
// it with Oniguruma, whose \s is U+0009 to U+000D, U+0085 and the Z categories. PCRE2's \s leaves
// out U+0085, so whitespace is written out as that class.
constexpr std::string_view kQwen2Pattern = R"((?i:'s|'t|'re|'ve|'m|'ll|'d))"
                                           R"(|[^\r\n\p{L}\p{N}]?\p{L}+)"
                                           R"(|\p{N})"
                                           R"(| ?[^\t-\r\x{85}\p{Z}\p{L}\p{N}]+[\r\n]*)"
                                           R"(|[\t-\r\x{85}\p{Z}]*[\r\n]+)"
                                           R"(|[\t-\r\x{85}\p{Z}]+(?![^\t-\r\x{85}\p{Z}]))"
                                           R"(|[\t-\r\x{85}\p{Z}]+)";

struct CodeDeleter {
    void operator()(pcre2_code_8* code) const { pcre2_code_free_8(code); }
};
struct MatchDataDeleter {
    void operator()(pcre2_match_data_8* data) const { pcre2_match_data_free_8(data); }
};

}  // namespace

struct Tokenizer::Impl {
    std::vector<std::string> tokens;
    std::vector<TokenType> types;
    std::unordered_map<std::string, std::int32_t> ids;
    std::unordered_map<std::string, std::int32_t> merge_rank;  // "left right" -> rank
    std::unique_ptr<pcre2_code_8, CodeDeleter> pattern;
    bool nfc = true;
    // Added tokens matched in raw text, indexed by first byte.
    std::array<std::vector<std::int32_t>, 256> specials_by_first_byte;

    [[nodiscard]] std::expected<std::string, Error> normalise(std::string_view text) const;
    [[nodiscard]] std::expected<void, Error> encode_text(std::string_view text,
                                                         std::vector<std::int32_t>& out) const;
    [[nodiscard]] std::expected<void, Error> encode_piece(std::string_view piece,
                                                          std::vector<std::int32_t>& out) const;
};

Tokenizer::Tokenizer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
Tokenizer::~Tokenizer() = default;

std::expected<Tokenizer, Error> Tokenizer::create(const Vocabulary& v) {
    if (v.tokens.empty() || v.tokens.size() != v.types.size()) {
        return fail("the vocabulary needs one type per token");
    }
    if (v.tokens.size() > static_cast<std::size_t>(INT32_MAX)) {
        return fail("the vocabulary is too large");
    }
    if (v.pre != "qwen2") {
        return fail("pre-tokenizer " + v.pre + " is not supported (qwen2 is)");
    }
    auto impl = std::make_unique<Impl>();
    impl->tokens = v.tokens;
    impl->types = v.types;
    impl->nfc = v.nfc;
    for (std::size_t i = 0; i < v.tokens.size(); ++i) {
        const auto id = static_cast<std::int32_t>(i);
        impl->ids.emplace(v.tokens[i], id);  // the first of any duplicates wins
        const TokenType t = v.types[i];
        if ((t == TokenType::control || t == TokenType::user_defined) && !v.tokens[i].empty()) {
            impl->specials_by_first_byte[static_cast<unsigned char>(v.tokens[i][0])].push_back(id);
        }
    }
    for (std::size_t r = 0; r < v.merges.size(); ++r) {
        const std::string& m = v.merges[r];
        const auto space = m.find(' ');
        if (space == std::string::npos || space == 0 || space + 1 == m.size() ||
            m.find(' ', space + 1) != std::string::npos) {
            return fail("merge " + std::to_string(r) + " is not two tokens separated by one space");
        }
        impl->merge_rank.emplace(m, static_cast<std::int32_t>(r));
    }
    int error = 0;
    PCRE2_SIZE error_offset = 0;
    impl->pattern.reset(pcre2_compile_8(reinterpret_cast<PCRE2_SPTR8>(kQwen2Pattern.data()),
                                        kQwen2Pattern.size(), PCRE2_UTF | PCRE2_UCP, &error, &error_offset,
                                        nullptr));
    if (!impl->pattern) {
        return fail("the pre-tokenizer pattern doesn't compile (PCRE2 error " + std::to_string(error) + ")");
    }
    return Tokenizer(std::move(impl));
}

std::expected<std::string, Error> Tokenizer::Impl::normalise(std::string_view text) const {
    // utf8proc_map also checks the text is valid UTF-8, so it runs even without NFC.
    const int options = UTF8PROC_STABLE | (nfc ? UTF8PROC_COMPOSE : 0);
    utf8proc_uint8_t* mapped = nullptr;
    const utf8proc_ssize_t n = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
                                            static_cast<utf8proc_ssize_t>(text.size()), &mapped,
                                            static_cast<utf8proc_option_t>(options));
    if (n < 0) {
        return fail(std::string("text is not valid UTF-8: ") + utf8proc_errmsg(n));
    }
    std::string out(reinterpret_cast<const char*>(mapped), static_cast<std::size_t>(n));
    std::free(mapped);  // NOLINT(cppcoreguidelines-no-malloc): utf8proc allocates with malloc
    return out;
}

// One piece from the pre-tokenizer: its bytes become byte-level symbols, and the adjacent pair
// with the lowest merge rank is merged, leftmost first on equal ranks, until none is left.
std::expected<void, Error> Tokenizer::Impl::encode_piece(std::string_view piece,
                                                         std::vector<std::int32_t>& out) const {
    const ByteAlphabet& a = alphabet();
    const std::size_t n = piece.size();
    std::vector<std::string> text(n);
    std::vector<std::size_t> next(n);
    std::vector<std::size_t> prev(n);
    std::vector<bool> alive(n, true);
    for (std::size_t i = 0; i < n; ++i) {
        text[i] = a.to_text[static_cast<unsigned char>(piece[i])];
        next[i] = i + 1;
        prev[i] = i == 0 ? n : i - 1;  // n means none
    }
    struct Candidate {
        std::int32_t rank;
        std::size_t left;
        std::size_t right;
        std::size_t left_size;
        std::size_t right_size;
        bool operator>(const Candidate& o) const { return rank != o.rank ? rank > o.rank : left > o.left; }
    };
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    auto consider = [&](std::size_t left, std::size_t right) {
        if (left >= n || right >= n) {
            return;
        }
        auto it = merge_rank.find(text[left] + " " + text[right]);
        if (it != merge_rank.end()) {
            queue.push({it->second, left, right, text[left].size(), text[right].size()});
        }
    };
    for (std::size_t i = 0; i + 1 < n; ++i) {
        consider(i, i + 1);
    }
    while (!queue.empty()) {
        const Candidate c = queue.top();
        queue.pop();
        // Skip candidates made stale by an earlier merge: symbols only ever grow, so unchanged
        // sizes mean unchanged symbols.
        if (!alive[c.left] || !alive[c.right] || next[c.left] != c.right ||
            text[c.left].size() != c.left_size || text[c.right].size() != c.right_size) {
            continue;
        }
        text[c.left] += text[c.right];
        alive[c.right] = false;
        next[c.left] = next[c.right];
        if (next[c.left] < n) {
            prev[next[c.left]] = c.left;
        }
        consider(prev[c.left], c.left);
        consider(c.left, next[c.left]);
    }
    for (std::size_t i = 0; i < n; i = next[i]) {
        auto it = ids.find(text[i]);
        if (it == ids.end()) {
            return fail("BPE produced a piece that isn't in the vocabulary");
        }
        out.push_back(it->second);
    }
    return {};
}

std::expected<void, Error> Tokenizer::Impl::encode_text(std::string_view raw,
                                                        std::vector<std::int32_t>& out) const {
    auto normalised = normalise(raw);
    if (!normalised) {
        return std::unexpected(normalised.error());
    }
    const std::string& text = *normalised;
    std::unique_ptr<pcre2_match_data_8, MatchDataDeleter> match(
        pcre2_match_data_create_from_pattern_8(pattern.get(), nullptr));
    const auto* subject = reinterpret_cast<PCRE2_SPTR8>(text.data());
    std::size_t offset = 0;
    while (offset < text.size()) {
        // The text was checked as UTF-8 by normalise(), so PCRE2 needn't check it again.
        const int rc = pcre2_match_8(pattern.get(), subject, text.size(), offset, PCRE2_NO_UTF_CHECK,
                                     match.get(), nullptr);
        std::size_t start = text.size();
        std::size_t end = text.size();
        if (rc >= 0) {
            const PCRE2_SIZE* ovector = pcre2_get_ovector_pointer_8(match.get());
            start = ovector[0];
            end = ovector[1];
        }
        // Text between matches is a piece too (the "Isolated" split keeps it).
        if (start > offset) {
            if (auto ok = encode_piece(std::string_view(text).substr(offset, start - offset), out); !ok) {
                return ok;
            }
        }
        if (end > start) {
            if (auto ok = encode_piece(std::string_view(text).substr(start, end - start), out); !ok) {
                return ok;
            }
            offset = end;
        } else {
            offset = start + 1;  // an empty match: step past one byte (no Qwen alternative is empty)
            while (offset < text.size() && (static_cast<unsigned char>(text[offset]) & 0xC0) == 0x80) {
                ++offset;
            }
        }
    }
    return {};
}

std::expected<std::vector<std::int32_t>, Error> Tokenizer::encode(std::string_view text,
                                                                  Specials specials) const {
    if (specials == Specials::as_text) {
        std::vector<std::int32_t> out;
        if (auto ok = impl_->encode_text(text, out); !ok) {
            return std::unexpected(ok.error());
        }
        return out;
    }
    const std::vector<std::uint8_t> everywhere(text.size(), 1);
    return encode(text, everywhere);
}

std::expected<std::vector<std::int32_t>, Error> Tokenizer::encode(
    std::string_view text, std::span<const std::uint8_t> special_allowed) const {
    if (special_allowed.size() != text.size()) {
        return fail("the special-token mask must have one entry per byte of the text");
    }
    // An added token may only start where every one of its bytes is allowed.
    auto allowed = [&](std::size_t from, std::size_t size) {
        for (std::size_t k = from; k < from + size; ++k) {
            if (special_allowed[k] == 0) {
                return false;
            }
        }
        return true;
    };
    // Split out added tokens first, matching the longest one at the leftmost position, as
    // Hugging Face does; the stretches between them are ordinary text.
    std::vector<std::int32_t> out;
    std::size_t start = 0;
    std::size_t i = 0;
    while (i < text.size()) {
        std::int32_t best = -1;
        std::size_t best_size = 0;
        for (std::int32_t id : impl_->specials_by_first_byte[static_cast<unsigned char>(text[i])]) {
            const std::string& t = impl_->tokens[static_cast<std::size_t>(id)];
            if (t.size() > best_size && text.substr(i).starts_with(t) && allowed(i, t.size())) {
                best = id;
                best_size = t.size();
            }
        }
        if (best < 0) {
            ++i;
            continue;
        }
        if (auto ok = impl_->encode_text(text.substr(start, i - start), out); !ok) {
            return std::unexpected(ok.error());
        }
        out.push_back(best);
        i += best_size;
        start = i;
    }
    if (auto ok = impl_->encode_text(text.substr(start), out); !ok) {
        return std::unexpected(ok.error());
    }
    return out;
}

std::string Tokenizer::decode(std::span<const std::int32_t> ids) const {
    const ByteAlphabet& a = alphabet();
    std::string out;
    for (std::int32_t id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= impl_->tokens.size()) {
            continue;  // out-of-range ids decode to nothing
        }
        const std::string& t = impl_->tokens[static_cast<std::size_t>(id)];
        const TokenType type = impl_->types[static_cast<std::size_t>(id)];
        if (type == TokenType::control || type == TokenType::user_defined) {
            out += t;
            continue;
        }
        // Map each byte-level character back to its byte.
        utf8proc_int32_t cp = 0;
        for (std::size_t i = 0; i < t.size();) {
            const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(t.data() + i),
                                            static_cast<utf8proc_ssize_t>(t.size() - i), &cp);
            if (n <= 0) {
                break;
            }
            if (cp >= 0 && static_cast<std::size_t>(cp) < a.to_byte.size() &&
                a.to_byte[static_cast<std::size_t>(cp)] >= 0) {
                out += static_cast<char>(a.to_byte[static_cast<std::size_t>(cp)]);
            } else {
                out.append(t, i, static_cast<std::size_t>(n));
            }
            i += static_cast<std::size_t>(n);
        }
    }
    return out;
}

std::size_t Tokenizer::size() const noexcept { return impl_->tokens.size(); }

TokenType Tokenizer::type(std::int32_t id) const { return impl_->types.at(static_cast<std::size_t>(id)); }

std::optional<std::int32_t> Tokenizer::find(std::string_view token) const {
    auto it = impl_->ids.find(std::string(token));
    if (it == impl_->ids.end()) {
        return std::nullopt;
    }
    return it->second;
}

}  // namespace tunvord::tokenizer
