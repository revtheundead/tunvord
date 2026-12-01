// The template parser: source text to the statement tree in ast.hpp.
//
// Whitespace follows Jinja as transformers configures it: a `-` inside a tag's delimiter strips
// all whitespace on that side; with lstrip_blocks, spaces and tabs before a block or comment tag
// at the start of a line are dropped; with trim_blocks, the newline after a block or comment tag
// is dropped; `+` turns either off for one tag. Newlines in text become "\n", and one newline at
// the very end of the source is dropped (keep_trailing_newline is off).
#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <optional>

#include "ast.hpp"

namespace tunvord::chat {

namespace {

std::unexpected<Error> fail(std::size_t line, const std::string& message) {
    return std::unexpected(Error{"template line " + std::to_string(line) + ": " + message});
}

// ---- Splitting the source into text and tags --------------------------------------------------

struct Chunk {
    enum class Kind : std::uint8_t { text, output, block };
    Kind kind;
    std::string content;
    std::size_t line;
};

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

std::string normalise_newlines(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\r') {
            out += '\n';
            if (i + 1 < s.size() && s[i + 1] == '\n') {
                ++i;
            }
        } else {
            out += s[i];
        }
    }
    return out;
}

// The end of a {{ }} or {% %} tag, skipping over string literals inside it.
std::optional<std::size_t> find_tag_end(const std::string& src, std::size_t from, std::string_view close) {
    char quote = 0;
    for (std::size_t i = from; i + 1 < src.size(); ++i) {
        const char c = src[i];
        if (quote != 0) {
            if (c == '\\') {
                ++i;
            } else if (c == quote) {
                quote = 0;
            }
        } else if (c == '\'' || c == '"') {
            quote = c;
        } else if (src.compare(i, close.size(), close) == 0) {
            return i;
        }
    }
    return std::nullopt;
}

std::expected<std::vector<Chunk>, Error> split(std::string_view source) {
    std::string src = normalise_newlines(source);
    if (!src.empty() && src.back() == '\n') {
        src.pop_back();
    }
    std::vector<Chunk> chunks;
    std::size_t pos = 0;
    std::size_t line = 1;
    bool strip_next = false;  // the previous tag ended with "-"
    bool trim_next = false;   // the previous tag was a block or comment (trim_blocks)
    auto count_lines = [&](std::size_t from, std::size_t to) {
        for (std::size_t i = from; i < to; ++i) {
            line += src[i] == '\n' ? 1U : 0U;
        }
    };
    while (pos <= src.size()) {
        std::size_t start = src.find('{', pos);
        while (start != std::string::npos && start + 1 < src.size() && src[start + 1] != '{' &&
               src[start + 1] != '%' && src[start + 1] != '#') {
            start = src.find('{', start + 1);
        }
        if (start != std::string::npos && start + 1 >= src.size()) {
            start = std::string::npos;
        }
        const std::size_t text_end = start == std::string::npos ? src.size() : start;
        std::string text = src.substr(pos, text_end - pos);
        if (strip_next) {
            std::size_t k = 0;
            while (k < text.size() && is_space(text[k])) {
                ++k;
            }
            text.erase(0, k);
        } else if (trim_next && !text.empty() && text[0] == '\n') {
            text.erase(0, 1);
        }
        const std::size_t text_line = line;
        count_lines(pos, text_end);
        if (start == std::string::npos) {
            if (!text.empty()) {
                chunks.push_back({Chunk::Kind::text, text, text_line});
            }
            break;
        }

        const char type = src[start + 1];
        const char marker = start + 2 < src.size() ? src[start + 2] : '\0';
        if (marker == '-') {
            while (!text.empty() && is_space(text.back())) {
                text.pop_back();
            }
        } else if (marker != '+' && (type == '%' || type == '#')) {
            // lstrip_blocks: drop spaces and tabs before the tag if nothing else precedes it on
            // its line in the source.
            std::size_t ws = start;
            while (ws > pos && (src[ws - 1] == ' ' || src[ws - 1] == '\t')) {
                --ws;
            }
            if (ws == 0 || src[ws - 1] == '\n') {
                // A `-%}` before may already have stripped some or all of them from the text.
                text.resize(text.size() - std::min(text.size(), start - ws));
            }
        }
        if (!text.empty()) {
            chunks.push_back({Chunk::Kind::text, text, text_line});
        }

        const std::size_t inner = start + 2 + (marker == '-' || marker == '+' ? 1 : 0);
        std::optional<std::size_t> end;
        if (type == '#') {
            const std::size_t e = src.find("#}", inner);
            end = e == std::string::npos ? std::nullopt : std::optional(e);
        } else {
            end = find_tag_end(src, inner, type == '{' ? "}}" : "%}");
        }
        if (!end) {
            return fail(line, std::string("unclosed ") + (type == '{' ? "{{" : type == '%' ? "{%" : "{#"));
        }
        std::string content = src.substr(inner, *end - inner);
        const bool strip_after = !content.empty() && content.back() == '-';
        const bool keep_newline = !content.empty() && content.back() == '+';
        if (strip_after || keep_newline) {
            content.pop_back();
        }
        if (type != '#') {
            chunks.push_back({type == '{' ? Chunk::Kind::output : Chunk::Kind::block, content, line});
        }
        count_lines(start, *end + 2);
        strip_next = strip_after;
        trim_next = type != '{' && !keep_newline;
        pos = *end + 2;
    }
    return chunks;
}

// ---- Expression tokens ------------------------------------------------------------------------

struct Token {
    enum class Kind : std::uint8_t { name, string, integer, real, op, end };
    Kind kind = Kind::end;
    std::string text;
};

void append_utf8(std::string& out, std::uint32_t cp) {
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

// A string literal's body with Python's escapes (Jinja decodes them with "unicode-escape").
std::string unescape(std::string_view s) {
    std::string out;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '\\' || i + 1 == s.size()) {
            out += s[i];
            continue;
        }
        const char c = s[++i];
        // \xNN, \uNNNN or \UNNNNNNNN: exactly `digits` hex digits after the escape letter at i.
        auto hex = [&](std::size_t digits) -> std::optional<std::uint32_t> {
            if (i + digits >= s.size()) {
                return std::nullopt;
            }
            std::uint32_t v = 0;
            const auto [end, ec] = std::from_chars(s.data() + i + 1, s.data() + i + 1 + digits, v, 16);
            if (ec != std::errc() || end != s.data() + i + 1 + digits || v > 0x10FFFF) {
                return std::nullopt;
            }
            i += digits;
            return v;
        };
        switch (c) {
            case 'n':
                out += '\n';
                break;
            case 't':
                out += '\t';
                break;
            case 'r':
                out += '\r';
                break;
            case '0':
                out += '\0';
                break;
            case 'a':
                out += '\a';
                break;
            case 'b':
                out += '\b';
                break;
            case 'f':
                out += '\f';
                break;
            case 'v':
                out += '\v';
                break;
            case '\\':
                out += '\\';
                break;
            case '\'':
                out += '\'';
                break;
            case '"':
                out += '"';
                break;
            case '\n':
                break;  // a backslash at the end of a line continues it
            case 'x':
            case 'u':
            case 'U': {
                const auto v = hex(c == 'x' ? 2 : c == 'u' ? 4 : 8);
                if (v) {
                    append_utf8(out, *v);
                } else {
                    out += '\\';
                    out += c;
                }
                break;
            }
            default:  // an unknown escape keeps its backslash
                out += '\\';
                out += c;
        }
    }
    return out;
}

std::expected<std::vector<Token>, Error> lex(std::string_view s, std::size_t line) {
    static constexpr std::array<std::string_view, 6> kTwoChar = {"//", "**", "==", "!=", "<=", ">="};
    static constexpr std::string_view kOneChar = "+-*/%~()[]{}.,:|=<>";
    std::vector<Token> tokens;
    std::size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (is_space(c)) {
            ++i;
        } else if (std::isalpha(static_cast<unsigned char>(c)) != 0 || c == '_') {
            std::size_t j = i;
            while (j < s.size() && (std::isalnum(static_cast<unsigned char>(s[j])) != 0 || s[j] == '_')) {
                ++j;
            }
            tokens.push_back({Token::Kind::name, std::string(s.substr(i, j - i))});
            i = j;
        } else if (std::isdigit(static_cast<unsigned char>(c)) != 0) {
            std::size_t j = i;
            bool real = false;
            while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) != 0 || s[j] == '_')) {
                ++j;
            }
            if (j + 1 < s.size() && s[j] == '.' && std::isdigit(static_cast<unsigned char>(s[j + 1])) != 0) {
                real = true;
                ++j;
                while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j])) != 0) {
                    ++j;
                }
            }
            if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
                std::size_t k = j + 1;
                if (k < s.size() && (s[k] == '+' || s[k] == '-')) {
                    ++k;
                }
                if (k < s.size() && std::isdigit(static_cast<unsigned char>(s[k])) != 0) {
                    real = true;
                    j = k;
                    while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j])) != 0) {
                        ++j;
                    }
                }
            }
            std::string digits;
            for (char d : s.substr(i, j - i)) {
                if (d != '_') {
                    digits += d;
                }
            }
            tokens.push_back({real ? Token::Kind::real : Token::Kind::integer, digits});
            i = j;
        } else if (c == '\'' || c == '"') {
            std::size_t j = i + 1;
            while (j < s.size() && s[j] != c) {
                j += s[j] == '\\' ? 2U : 1U;
            }
            if (j >= s.size()) {
                return fail(line, "unterminated string");
            }
            tokens.push_back({Token::Kind::string, unescape(s.substr(i + 1, j - i - 1))});
            i = j + 1;
        } else {
            std::string_view op;
            for (std::string_view two : kTwoChar) {
                if (s.substr(i, 2) == two) {
                    op = two;
                }
            }
            if (op.empty() && kOneChar.find(c) != std::string_view::npos) {
                op = s.substr(i, 1);
            }
            if (op.empty()) {
                return fail(line, std::string("unexpected character '") + c + "'");
            }
            tokens.push_back({Token::Kind::op, std::string(op)});
            i += op.size();
        }
    }
    tokens.push_back({Token::Kind::end, ""});
    return tokens;
}

// ---- Expressions ------------------------------------------------------------------------------

class ExprParser {
  public:
    ExprParser(std::vector<Token> tokens, std::size_t line, std::size_t max_depth)
        : tokens_(std::move(tokens)), line_(line), max_depth_(max_depth) {}

    std::expected<ExprPtr, Error> expression(bool with_conditional = true) {
        if (++depth_ > max_depth_) {
            return fail(line_, "expression nested too deeply");
        }
        auto node = or_();
        if (node && with_conditional && is_name("if")) {
            next();
            auto condition = or_();
            if (!condition) {
                return condition;
            }
            ExprPtr otherwise;
            if (is_name("else")) {
                next();
                auto e = expression();
                if (!e) {
                    return e;
                }
                otherwise = std::move(*e);
            }
            node = make(Expr::Kind::conditional, "", std::move(*node), std::move(*condition),
                        std::move(otherwise));
        }
        --depth_;
        return node;
    }

    [[nodiscard]] bool at_end() const { return peek().kind == Token::Kind::end; }
    [[nodiscard]] const Token& peek(std::size_t ahead = 0) const {
        return tokens_[std::min(pos_ + ahead, tokens_.size() - 1)];
    }
    void next() { pos_ = std::min(pos_ + 1, tokens_.size() - 1); }
    [[nodiscard]] bool is_name(std::string_view n) const {
        return peek().kind == Token::Kind::name && peek().text == n;
    }
    [[nodiscard]] bool is_op(std::string_view o) const {
        return peek().kind == Token::Kind::op && peek().text == o;
    }
    std::expected<std::string, Error> expect_name() {
        if (peek().kind != Token::Kind::name) {
            return fail(line_, "expected a name, found '" + peek().text + "'");
        }
        std::string n = peek().text;
        next();
        return n;
    }
    std::expected<void, Error> expect_op(std::string_view o) {
        if (!is_op(o)) {
            return fail(line_, "expected '" + std::string(o) + "', found '" + peek().text + "'");
        }
        next();
        return {};
    }
    std::expected<void, Error> expect_end() {
        if (!at_end()) {
            return fail(line_, "unexpected '" + peek().text + "'");
        }
        return {};
    }

  private:
    ExprPtr make(Expr::Kind kind, std::string name, ExprPtr a = nullptr, ExprPtr b = nullptr,
                 ExprPtr c = nullptr) {
        auto e = std::make_unique<Expr>();
        e->kind = kind;
        e->name = std::move(name);
        e->a = std::move(a);
        e->b = std::move(b);
        e->c = std::move(c);
        e->line = line_;
        return e;
    }

    using Next = std::expected<ExprPtr, Error> (ExprParser::*)();

    // left (op right)* for one precedence level.
    std::expected<ExprPtr, Error> binary_level(Next operand, std::initializer_list<std::string_view> ops,
                                               Expr::Kind kind) {
        auto left = (this->*operand)();
        while (left) {
            std::string op;
            for (std::string_view o : ops) {
                if ((peek().kind == Token::Kind::op || peek().kind == Token::Kind::name) &&
                    peek().text == o) {
                    op = o;
                }
            }
            if (op.empty()) {
                break;
            }
            next();
            auto right = (this->*operand)();
            if (!right) {
                return right;
            }
            left = make(kind, op, std::move(*left), std::move(*right));
        }
        return left;
    }

    std::expected<ExprPtr, Error> or_() { return binary_level(&ExprParser::and_, {"or"}, Expr::Kind::or_); }
    std::expected<ExprPtr, Error> and_() {
        return binary_level(&ExprParser::not_, {"and"}, Expr::Kind::and_);
    }

    std::expected<ExprPtr, Error> not_() {
        if (is_name("not")) {
            next();
            auto operand = not_();
            if (!operand) {
                return operand;
            }
            return make(Expr::Kind::unary, "not", std::move(*operand));
        }
        return compare();
    }

    // Comparisons, chained as Python chains them: a < b < c means a < b and b < c.
    std::expected<ExprPtr, Error> compare() {
        auto left = math1();
        if (!left) {
            return left;
        }
        ExprPtr result;
        const Expr* previous = left->get();
        ExprPtr first = std::move(*left);
        while (true) {
            std::string op;
            if (peek().kind == Token::Kind::op &&
                (is_op("==") || is_op("!=") || is_op("<") || is_op(">") || is_op("<=") || is_op(">="))) {
                op = peek().text;
                next();
            } else if (is_name("in")) {
                op = "in";
                next();
            } else if (is_name("not") && peek(1).kind == Token::Kind::name && peek(1).text == "in") {
                op = "not in";
                next();
                next();
            } else {
                break;
            }
            auto right = math1();
            if (!right) {
                return right;
            }
            // The left operand of each link after the first is a copy of the previous right one.
            ExprPtr lhs = first ? std::move(first) : clone(*previous);
            previous = right->get();
            auto link = make(Expr::Kind::compare, op, std::move(lhs), std::move(*right));
            result =
                result ? make(Expr::Kind::and_, "and", std::move(result), std::move(link)) : std::move(link);
        }
        return result ? std::move(result) : std::move(first);
    }

    static ExprPtr clone(const Expr& e) {
        auto c = std::make_unique<Expr>();
        c->kind = e.kind;
        c->value = e.value;
        c->name = e.name;
        c->negate = e.negate;
        c->line = e.line;
        c->a = e.a ? clone(*e.a) : nullptr;
        c->b = e.b ? clone(*e.b) : nullptr;
        c->c = e.c ? clone(*e.c) : nullptr;
        c->d = e.d ? clone(*e.d) : nullptr;
        for (const auto& arg : e.args) {
            c->args.push_back(arg ? clone(*arg) : nullptr);
        }
        for (const auto& [k, v] : e.kwargs) {
            c->kwargs.emplace_back(k, v ? clone(*v) : nullptr);
        }
        return c;
    }

    std::expected<ExprPtr, Error> math1() {
        return binary_level(&ExprParser::concat, {"+", "-"}, Expr::Kind::binary);
    }
    std::expected<ExprPtr, Error> concat() {
        return binary_level(&ExprParser::math2, {"~"}, Expr::Kind::binary);
    }
    std::expected<ExprPtr, Error> math2() {
        return binary_level(&ExprParser::pow, {"*", "/", "//", "%"}, Expr::Kind::binary);
    }
    std::expected<ExprPtr, Error> pow() {
        return binary_level(&ExprParser::unary_with_filters, {"**"}, Expr::Kind::binary);
    }

    std::expected<ExprPtr, Error> unary_with_filters() { return unary(true); }

    // As Jinja: a sign applies to the operand without its filters (-x|abs is abs(-x)).
    std::expected<ExprPtr, Error> unary(bool with_filters) {
        std::expected<ExprPtr, Error> node;
        if (is_op("-") || is_op("+")) {
            const std::string sign = peek().text;
            next();
            auto operand = unary(false);
            if (!operand) {
                return operand;
            }
            node = make(Expr::Kind::unary, sign, std::move(*operand));
        } else {
            node = primary();
        }
        if (!node) {
            return node;
        }
        node = postfix(std::move(*node));
        if (node && with_filters) {
            node = filters(std::move(*node));
        }
        return node;
    }

    std::expected<ExprPtr, Error> primary() {
        const Token t = peek();
        switch (t.kind) {
            case Token::Kind::name: {
                next();
                auto e = make(Expr::Kind::literal, "");
                if (t.text == "true" || t.text == "True") {
                    e->value = Value::boolean(true);
                } else if (t.text == "false" || t.text == "False") {
                    e->value = Value::boolean(false);
                } else if (t.text == "none" || t.text == "None") {
                    e->value = Value::none();
                } else {
                    e->kind = Expr::Kind::name;
                    e->name = t.text;
                }
                return e;
            }
            case Token::Kind::string: {
                // Adjacent string literals join, as in Python.
                std::string text;
                while (peek().kind == Token::Kind::string) {
                    text += peek().text;
                    next();
                }
                auto e = make(Expr::Kind::literal, "");
                e->value = Value::string(text);
                return e;
            }
            case Token::Kind::integer: {
                next();
                auto e = make(Expr::Kind::literal, "");
                std::int64_t i = 0;
                const auto [end, ec] = std::from_chars(t.text.data(), t.text.data() + t.text.size(), i);
                if (ec != std::errc() || end != t.text.data() + t.text.size()) {
                    return fail(line_, "integer " + t.text + " is too large");
                }
                e->value = Value::integer(i);
                return e;
            }
            case Token::Kind::real: {
                next();
                auto e = make(Expr::Kind::literal, "");
                double d = 0;
                (void)std::from_chars(t.text.data(), t.text.data() + t.text.size(),
                                      d);  // the lexer checked the form
                e->value = Value::real(d);
                return e;
            }
            case Token::Kind::op:
                if (t.text == "(") {
                    next();
                    auto items = sequence(")");
                    if (!items) {
                        return std::unexpected(items.error());
                    }
                    // (a) is a; (a,) and (a, b) are tuples, which act as lists here.
                    if (items->first.size() == 1 && !items->second) {
                        return std::move(items->first[0]);
                    }
                    auto e = make(Expr::Kind::list, "");
                    e->args = std::move(items->first);
                    return e;
                }
                if (t.text == "[") {
                    next();
                    auto items = sequence("]");
                    if (!items) {
                        return std::unexpected(items.error());
                    }
                    auto e = make(Expr::Kind::list, "");
                    e->args = std::move(items->first);
                    return e;
                }
                if (t.text == "{") {
                    next();
                    auto e = make(Expr::Kind::dict, "");
                    while (!is_op("}")) {
                        auto key = expression();
                        if (!key) {
                            return key;
                        }
                        if (auto ok = expect_op(":"); !ok) {
                            return std::unexpected(ok.error());
                        }
                        auto value = expression();
                        if (!value) {
                            return value;
                        }
                        e->args.push_back(std::move(*key));
                        e->args.push_back(std::move(*value));
                        if (!is_op(",")) {
                            break;
                        }
                        next();
                    }
                    if (auto ok = expect_op("}"); !ok) {
                        return std::unexpected(ok.error());
                    }
                    return e;
                }
                break;
            case Token::Kind::end:
                return fail(line_, "expression ends too early");
        }
        return fail(line_, "unexpected '" + t.text + "'");
    }

    // Comma-separated expressions up to `close`; the bool says whether a comma was seen.
    std::expected<std::pair<std::vector<ExprPtr>, bool>, Error> sequence(std::string_view close) {
        std::vector<ExprPtr> items;
        bool comma = false;
        while (!is_op(close)) {
            auto item = expression();
            if (!item) {
                return std::unexpected(item.error());
            }
            items.push_back(std::move(*item));
            if (!is_op(",")) {
                break;
            }
            comma = true;
            next();
        }
        if (auto ok = expect_op(close); !ok) {
            return std::unexpected(ok.error());
        }
        return std::pair{std::move(items), comma};
    }

    // Arguments of a call, filter or test: positional, then name=value.
    std::expected<void, Error> call_arguments(Expr& e) {
        if (auto ok = expect_op("("); !ok) {
            return ok;
        }
        while (!is_op(")")) {
            if (peek().kind == Token::Kind::name && peek(1).kind == Token::Kind::op && peek(1).text == "=") {
                std::string key = peek().text;
                next();
                next();
                auto value = expression();
                if (!value) {
                    return std::unexpected(value.error());
                }
                e.kwargs.emplace_back(std::move(key), std::move(*value));
            } else {
                auto value = expression();
                if (!value) {
                    return std::unexpected(value.error());
                }
                e.args.push_back(std::move(*value));
            }
            if (!is_op(",")) {
                break;
            }
            next();
        }
        return expect_op(")");
    }

    std::expected<ExprPtr, Error> postfix(ExprPtr node) {
        while (true) {
            if (is_op(".")) {
                next();
                if (peek().kind == Token::Kind::integer) {  // x.0 is x[0]
                    auto index = make(Expr::Kind::literal, "");
                    std::int64_t i = 0;
                    (void)std::from_chars(peek().text.data(), peek().text.data() + peek().text.size(), i);
                    index->value = Value::integer(i);
                    next();
                    node = make(Expr::Kind::item, "", std::move(node), std::move(index));
                    continue;
                }
                auto name = expect_name();
                if (!name) {
                    return std::unexpected(name.error());
                }
                node = make(Expr::Kind::attribute, *name, std::move(node));
            } else if (is_op("[")) {
                next();
                auto subscript = this->subscript(std::move(node));
                if (!subscript) {
                    return subscript;
                }
                node = std::move(*subscript);
            } else if (is_op("(")) {
                auto call = make(Expr::Kind::call, "", std::move(node));
                if (auto ok = call_arguments(*call); !ok) {
                    return std::unexpected(ok.error());
                }
                node = std::move(call);
            } else {
                return node;
            }
        }
    }

    // After "[": an index, or a slice start:stop:step with any part left out.
    std::expected<ExprPtr, Error> subscript(ExprPtr target) {
        std::array<ExprPtr, 3> parts;
        std::size_t part = 0;
        bool is_slice = false;
        while (!is_op("]")) {
            if (is_op(":")) {
                is_slice = true;
                if (++part > 2) {
                    return fail(line_, "a slice has at most three parts");
                }
                next();
                continue;
            }
            auto e = expression();
            if (!e) {
                return e;
            }
            parts[part] = std::move(*e);
            if (!is_op(":") && !is_op("]")) {
                return fail(line_, "expected ':' or ']' in a subscript");
            }
        }
        next();
        if (!is_slice) {
            if (!parts[0]) {
                return fail(line_, "empty subscript");
            }
            return make(Expr::Kind::item, "", std::move(target), std::move(parts[0]));
        }
        auto e = make(Expr::Kind::slice, "", std::move(target), std::move(parts[0]), std::move(parts[1]));
        e->d = std::move(parts[2]);
        return e;
    }

    std::expected<ExprPtr, Error> filters(ExprPtr node) {
        while (true) {
            if (is_op("|")) {
                next();
                auto name = expect_name();
                if (!name) {
                    return std::unexpected(name.error());
                }
                auto f = make(Expr::Kind::filter, *name, std::move(node));
                if (is_op("(")) {
                    if (auto ok = call_arguments(*f); !ok) {
                        return std::unexpected(ok.error());
                    }
                }
                node = std::move(f);
            } else if (is_name("is")) {
                next();
                bool negate = false;
                if (is_name("not")) {
                    negate = true;
                    next();
                }
                auto name = expect_name();
                if (!name) {
                    return std::unexpected(name.error());
                }
                auto t = make(Expr::Kind::test, *name, std::move(node));
                t->negate = negate;
                if (is_op("(")) {
                    if (auto ok = call_arguments(*t); !ok) {
                        return std::unexpected(ok.error());
                    }
                } else if ((peek().kind == Token::Kind::name || peek().kind == Token::Kind::string ||
                            peek().kind == Token::Kind::integer || peek().kind == Token::Kind::real ||
                            is_op("[") || is_op("{")) &&
                           !is_name("else") && !is_name("or") && !is_name("and") && !is_name("if")) {
                    // One argument without parentheses: x is divisibleby 3.
                    auto arg = primary();
                    if (!arg) {
                        return arg;
                    }
                    auto with_postfix = postfix(std::move(*arg));
                    if (!with_postfix) {
                        return with_postfix;
                    }
                    t->args.push_back(std::move(*with_postfix));
                }
                node = std::move(t);
            } else if (is_op("(")) {
                auto call = make(Expr::Kind::call, "", std::move(node));
                if (auto ok = call_arguments(*call); !ok) {
                    return std::unexpected(ok.error());
                }
                node = std::move(call);
            } else {
                return node;
            }
        }
    }

    std::vector<Token> tokens_;
    std::size_t pos_ = 0;
    std::size_t line_;
    std::size_t depth_ = 0;
    std::size_t max_depth_;
};

// ---- Statements -------------------------------------------------------------------------------

class StmtParser {
  public:
    StmtParser(std::vector<Chunk> chunks, Limits limits) : chunks_(std::move(chunks)), limits_(limits) {}

    // Statements up to one of the `ends` keywords (or the end of the template if ends is empty).
    // Returns the body and the keyword that ended it, with the parser left on that tag.
    std::expected<std::pair<Body, std::string>, Error> body(std::initializer_list<std::string_view> ends,
                                                            std::size_t depth) {
        if (depth > limits_.max_depth) {
            return fail(line(), "blocks nested too deeply");
        }
        Body out;
        while (pos_ < chunks_.size()) {
            const Chunk& chunk = chunks_[pos_];
            if (chunk.kind == Chunk::Kind::text) {
                Stmt s;
                s.kind = Stmt::Kind::text;
                s.text = chunk.content;
                s.line = chunk.line;
                out.push_back(std::move(s));
                ++pos_;
                continue;
            }
            auto tokens = lex(chunk.content, chunk.line);
            if (!tokens) {
                return std::unexpected(tokens.error());
            }
            ExprParser p(std::move(*tokens), chunk.line, limits_.max_depth);
            if (chunk.kind == Chunk::Kind::output) {
                auto e = p.expression();
                if (!e) {
                    return std::unexpected(e.error());
                }
                if (auto ok = p.expect_end(); !ok) {
                    return std::unexpected(ok.error());
                }
                Stmt s;
                s.kind = Stmt::Kind::output;
                s.expr = std::move(*e);
                s.line = chunk.line;
                out.push_back(std::move(s));
                ++pos_;
                continue;
            }
            auto keyword = p.expect_name();
            if (!keyword) {
                return std::unexpected(keyword.error());
            }
            for (std::string_view end : ends) {
                if (*keyword == end) {
                    return std::pair{std::move(out), *keyword};
                }
            }
            ++pos_;
            auto stmt = statement(*keyword, p, chunk.line, depth);
            if (!stmt) {
                return std::unexpected(stmt.error());
            }
            if (*stmt) {
                out.push_back(std::move(**stmt));
            }
        }
        if (ends.size() > 0) {
            return fail(line(), "missing {% " + std::string(*ends.begin()) + " %}");
        }
        return std::pair{std::move(out), std::string()};
    }

  private:
    [[nodiscard]] std::size_t line() const {
        return pos_ < chunks_.size() ? chunks_[pos_].line : chunks_.back().line;
    }

    // The current tag's tokens after its keyword, which must be exactly `keyword` with nothing after.
    std::expected<void, Error> closing(std::string_view keyword) {
        const Chunk& chunk = chunks_[pos_];
        auto tokens = lex(chunk.content, chunk.line);
        if (!tokens) {
            return std::unexpected(tokens.error());
        }
        ExprParser p(std::move(*tokens), chunk.line, limits_.max_depth);
        if (auto name = p.expect_name(); !name) {
            return std::unexpected(name.error());
        }
        ++pos_;
        if (!p.at_end()) {
            return fail(chunk.line, "unexpected '" + p.peek().text + "' after " + std::string(keyword));
        }
        return {};
    }

    std::expected<std::optional<Stmt>, Error> statement(const std::string& keyword, ExprParser& p,
                                                        std::size_t line, std::size_t depth) {
        Stmt s;
        s.line = line;
        if (keyword == "if") {
            s.kind = Stmt::Kind::if_;
            auto condition = p.expression();
            if (!condition) {
                return std::unexpected(condition.error());
            }
            if (auto ok = p.expect_end(); !ok) {
                return std::unexpected(ok.error());
            }
            while (true) {
                auto branch = body({"elif", "else", "endif"}, depth + 1);
                if (!branch) {
                    return std::unexpected(branch.error());
                }
                s.branches.emplace_back(std::move(*condition), std::move(branch->first));
                if (branch->second == "elif") {
                    const Chunk& chunk = chunks_[pos_];
                    auto tokens = lex(chunk.content, chunk.line);
                    if (!tokens) {
                        return std::unexpected(tokens.error());
                    }
                    ExprParser q(std::move(*tokens), chunk.line, limits_.max_depth);
                    if (auto name = q.expect_name(); !name) {
                        return std::unexpected(name.error());
                    }
                    condition = q.expression();
                    if (!condition) {
                        return std::unexpected(condition.error());
                    }
                    if (auto ok = q.expect_end(); !ok) {
                        return std::unexpected(ok.error());
                    }
                    ++pos_;
                    continue;
                }
                if (branch->second == "else") {
                    if (auto ok = closing("else"); !ok) {
                        return std::unexpected(ok.error());
                    }
                    auto rest = body({"endif"}, depth + 1);
                    if (!rest) {
                        return std::unexpected(rest.error());
                    }
                    s.else_body = std::move(rest->first);
                }
                if (auto ok = closing("endif"); !ok) {
                    return std::unexpected(ok.error());
                }
                return s;
            }
        }
        if (keyword == "for") {
            s.kind = Stmt::Kind::for_;
            do {
                auto name = p.expect_name();
                if (!name) {
                    return std::unexpected(name.error());
                }
                s.targets.push_back(*name);
                if (!p.is_op(",")) {
                    break;
                }
                p.next();
            } while (true);
            if (!p.is_name("in")) {
                return fail(line, "expected 'in' in a for loop");
            }
            p.next();
            auto iterable = p.expression(false);
            if (!iterable) {
                return std::unexpected(iterable.error());
            }
            s.expr = std::move(*iterable);
            if (p.is_name("if")) {
                p.next();
                auto filter = p.expression(false);
                if (!filter) {
                    return std::unexpected(filter.error());
                }
                s.filter = std::move(*filter);
            }
            if (p.is_name("recursive")) {
                return fail(line, "recursive loops are not supported");
            }
            if (auto ok = p.expect_end(); !ok) {
                return std::unexpected(ok.error());
            }
            auto loop_body = body({"else", "endfor"}, depth + 1);
            if (!loop_body) {
                return std::unexpected(loop_body.error());
            }
            s.body = std::move(loop_body->first);
            if (loop_body->second == "else") {
                if (auto ok = closing("else"); !ok) {
                    return std::unexpected(ok.error());
                }
                auto rest = body({"endfor"}, depth + 1);
                if (!rest) {
                    return std::unexpected(rest.error());
                }
                s.else_body = std::move(rest->first);
            }
            if (auto ok = closing("endfor"); !ok) {
                return std::unexpected(ok.error());
            }
            return s;
        }
        if (keyword == "set") {
            s.kind = Stmt::Kind::set;
            auto name = p.expect_name();
            if (!name) {
                return std::unexpected(name.error());
            }
            s.targets.push_back(*name);
            if (p.is_op(".")) {
                p.next();
                auto attribute = p.expect_name();
                if (!attribute) {
                    return std::unexpected(attribute.error());
                }
                s.attribute = *attribute;
            }
            if (!p.is_op("=")) {
                return fail(line, "only {% set name = value %} is supported");
            }
            p.next();
            auto value = p.expression();
            if (!value) {
                return std::unexpected(value.error());
            }
            if (auto ok = p.expect_end(); !ok) {
                return std::unexpected(ok.error());
            }
            s.expr = std::move(*value);
            return s;
        }
        if (keyword == "break" || keyword == "continue") {
            s.kind = keyword == "break" ? Stmt::Kind::break_ : Stmt::Kind::continue_;
            if (auto ok = p.expect_end(); !ok) {
                return std::unexpected(ok.error());
            }
            return s;
        }
        if (keyword == "generation" || keyword == "endgeneration") {
            // transformers' {% generation %} only marks assistant text for training masks.
            return std::optional<Stmt>{};
        }
        return fail(line, "{% " + keyword + " %} is not supported");
    }

    std::vector<Chunk> chunks_;
    std::size_t pos_ = 0;
    Limits limits_;
};

}  // namespace

std::expected<Template, Error> Template::parse(std::string_view source, Limits limits) {
    auto chunks = split(source);
    if (!chunks) {
        return std::unexpected(chunks.error());
    }
    if (chunks->empty()) {
        auto program = std::make_unique<Program>();
        program->limits = limits;
        return Template(std::move(program));
    }
    StmtParser parser(std::move(*chunks), limits);
    auto body = parser.body({}, 0);
    if (!body) {
        return std::unexpected(body.error());
    }
    auto program = std::make_unique<Program>();
    program->body = std::move(body->first);
    program->limits = limits;
    return Template(std::move(program));
}

Template::Template(std::unique_ptr<Program> program) : program_(std::move(program)) {}
Template::Template(Template&&) noexcept = default;
Template& Template::operator=(Template&&) noexcept = default;
Template::~Template() = default;

}  // namespace tunvord::chat
