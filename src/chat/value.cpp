#include "tunvord/chat/value.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace tunvord::chat {

const Value* Dict::find(std::string_view key) const {
    for (const auto& [k, v] : items) {
        if (k == key) {
            return &v;
        }
    }
    return nullptr;
}

Value* Dict::find(std::string_view key) {
    for (auto& [k, v] : items) {
        if (k == key) {
            return &v;
        }
    }
    return nullptr;
}

void Dict::set(const std::string& key, Value value) {
    if (Value* existing = find(key)) {
        *existing = std::move(value);
    } else {
        items.emplace_back(key, std::move(value));
    }
}

Value Value::none(OriginId o) {
    Value v;
    v.type_ = Type::none;
    v.origin_ = o;
    return v;
}
Value Value::boolean(bool b, OriginId o) {
    Value v;
    v.type_ = Type::boolean;
    v.b_ = b;
    v.origin_ = o;
    return v;
}
Value Value::integer(std::int64_t i, OriginId o) {
    Value v;
    v.type_ = Type::integer;
    v.i_ = i;
    v.origin_ = o;
    return v;
}
Value Value::real(double d, OriginId o) {
    Value v;
    v.type_ = Type::real;
    v.d_ = d;
    v.origin_ = o;
    return v;
}
Value Value::string(MarkedString s) {
    Value v;
    v.type_ = Type::string;
    v.s_ = std::move(s);
    return v;
}
Value Value::string(std::string_view s, OriginId o) { return string(MarkedString(s, o)); }
Value Value::list(List items, OriginId o) {
    Value v;
    v.type_ = Type::list;
    v.list_ = std::make_shared<List>(std::move(items));
    v.origin_ = o;
    return v;
}
Value Value::dict(Dict d, OriginId o) {
    Value v;
    v.type_ = Type::dict;
    v.dict_ = std::make_shared<Dict>(std::move(d));
    v.origin_ = o;
    return v;
}
Value Value::function(Function f) {
    Value v;
    v.type_ = Type::function;
    v.function_ = std::make_shared<Function>(std::move(f));
    return v;
}

bool Value::truthy() const noexcept {
    switch (type_) {
        case Type::undefined:
        case Type::none:
            return false;
        case Type::boolean:
            return b_;
        case Type::integer:
            return i_ != 0;
        case Type::real:
            return d_ != 0;
        case Type::string:
            return !s_.text.empty();
        case Type::list:
            return !list_->empty();
        case Type::dict:
            return !dict_->items.empty();
        case Type::function:
            return true;
    }
    return false;
}

bool equal(const Value& a, const Value& b) {
    using T = Value::Type;
    // Python treats True and False as 1 and 0 in comparisons with numbers.
    auto numeric = [](const Value& v) { return v.is_number() || v.is(T::boolean); };
    auto number = [](const Value& v) { return v.is(T::boolean) ? (v.as_bool() ? 1.0 : 0.0) : v.as_number(); };
    if (numeric(a) && numeric(b)) {
        if (a.is(T::integer) && b.is(T::integer)) {
            return a.as_int() == b.as_int();
        }
        return number(a) == number(b);
    }
    if (a.type() != b.type()) {
        return false;
    }
    switch (a.type()) {
        case T::undefined:
        case T::none:
            return true;
        case T::string:
            return a.as_string().text == b.as_string().text;
        case T::list: {
            const List& x = a.as_list();
            const List& y = b.as_list();
            if (x.size() != y.size()) {
                return false;
            }
            for (std::size_t i = 0; i < x.size(); ++i) {
                if (!equal(x[i], y[i])) {
                    return false;
                }
            }
            return true;
        }
        case T::dict: {
            const Dict& x = a.as_dict();
            const Dict& y = b.as_dict();
            if (x.items.size() != y.items.size()) {
                return false;
            }
            for (const auto& [k, v] : x.items) {
                const Value* other = y.find(k);
                if (other == nullptr || !equal(v, *other)) {
                    return false;
                }
            }
            return true;
        }
        case T::function:
            return &a.as_function() == &b.as_function();
        case T::boolean:
        case T::integer:
        case T::real:
            break;
    }
    return false;
}

std::string python_float(double d) {
    if (std::isnan(d)) {
        return "nan";
    }
    if (std::isinf(d)) {
        return d > 0 ? "inf" : "-inf";
    }
    if (d == 0) {
        return std::signbit(d) ? "-0.0" : "0.0";
    }
    // The shortest digits that read back exactly, from to_chars in scientific form: "d.ddde+XX".
    std::array<char, 64> buf{};
    const auto [end, ec] =
        std::to_chars(buf.data(), buf.data() + buf.size(), d, std::chars_format::scientific);
    const std::string sci(buf.data(), end);
    const bool negative = sci[0] == '-';
    const std::size_t e = sci.find('e');
    std::string digits;
    for (std::size_t i = negative ? 1 : 0; i < e; ++i) {
        if (sci[i] != '.') {
            digits += sci[i];
        }
    }
    const int exponent = std::stoi(sci.substr(e + 1));
    const int point = exponent + 1;  // digits before the decimal point
    std::string out = negative ? "-" : "";
    if (point > -4 && point <= 16) {
        if (point <= 0) {
            out += "0." + std::string(static_cast<std::size_t>(-point), '0') + digits;
        } else if (static_cast<std::size_t>(point) >= digits.size()) {
            out += digits + std::string(static_cast<std::size_t>(point) - digits.size(), '0') + ".0";
        } else {
            out += digits.substr(0, static_cast<std::size_t>(point)) + "." +
                   digits.substr(static_cast<std::size_t>(point));
        }
        return out;
    }
    out += digits.substr(0, 1);
    if (digits.size() > 1) {
        out += "." + digits.substr(1);
    }
    // The exponent has a sign and at least two digits, as in Python: 1e-05, 1e+16, 1e+300.
    const std::string digits_of_exponent = std::to_string(std::abs(exponent));
    return out + (exponent < 0 ? "e-" : "e+") + (digits_of_exponent.size() < 2 ? "0" : "") +
           digits_of_exponent;
}

namespace {

// repr() of a string: single quotes unless the text has a single quote and no double quote.
void append_repr(MarkedString& out, const MarkedString& s) {
    const bool has_single = s.text.find('\'') != std::string::npos;
    const bool has_double = s.text.find('"') != std::string::npos;
    const char quote = has_single && !has_double ? '"' : '\'';
    const OriginId edge = s.origin.empty() ? kTemplate : s.origin.front();
    out.append(std::string_view(&quote, 1), edge);
    for (std::size_t i = 0; i < s.text.size(); ++i) {
        const char c = s.text[i];
        const OriginId o = s.origin[i];
        const auto u = static_cast<unsigned char>(c);
        if (c == '\\' || c == quote) {
            out.append(std::string("\\") + c, o);
        } else if (c == '\n') {
            out.append("\\n", o);
        } else if (c == '\r') {
            out.append("\\r", o);
        } else if (c == '\t') {
            out.append("\\t", o);
        } else if (u < 0x20 || u == 0x7F) {
            std::array<char, 8> esc{};
            (void)std::snprintf(esc.data(), esc.size(), "\\x%02x", u);
            out.append(esc.data(), o);
        } else {
            out.append(std::string_view(&c, 1), o);
        }
    }
    out.append(std::string_view(&quote, 1), s.origin.empty() ? kTemplate : s.origin.back());
}

void append_repr(MarkedString& out, const Value& v) {
    using T = Value::Type;
    switch (v.type()) {
        case T::string:
            append_repr(out, v.as_string());
            return;
        case T::list: {
            out.append("[", v.origin());
            bool first = true;
            for (const Value& item : v.as_list()) {
                out.append(first ? "" : ", ", v.origin());
                first = false;
                append_repr(out, item);
            }
            out.append("]", v.origin());
            return;
        }
        case T::dict: {
            out.append("{", v.origin());
            bool first = true;
            for (const auto& [k, item] : v.as_dict().items) {
                out.append(first ? "" : ", ", v.origin());
                first = false;
                append_repr(out, MarkedString(k, v.origin()));
                out.append(": ", v.origin());
                append_repr(out, item);
            }
            out.append("}", v.origin());
            return;
        }
        default:
            out.append(to_string(v));
    }
}

// json.dumps' string escaping with ensure_ascii=False: quotes, backslashes and control
// characters are escaped, everything else is copied.
void append_json_string(MarkedString& out, const MarkedString& s, OriginId edge) {
    out.append("\"", edge);
    for (std::size_t i = 0; i < s.text.size(); ++i) {
        const char c = s.text[i];
        const OriginId o = s.origin[i];
        const auto u = static_cast<unsigned char>(c);
        switch (c) {
            case '"':
                out.append("\\\"", o);
                break;
            case '\\':
                out.append("\\\\", o);
                break;
            case '\n':
                out.append("\\n", o);
                break;
            case '\r':
                out.append("\\r", o);
                break;
            case '\t':
                out.append("\\t", o);
                break;
            case '\b':
                out.append("\\b", o);
                break;
            case '\f':
                out.append("\\f", o);
                break;
            default:
                if (u < 0x20) {
                    std::array<char, 8> esc{};
                    (void)std::snprintf(esc.data(), esc.size(), "\\u%04x", u);
                    out.append(esc.data(), o);
                } else {
                    out.append(std::string_view(&c, 1), o);
                }
        }
    }
    out.append("\"", edge);
}

std::expected<void, Error> append_json(MarkedString& out, const Value& v, int indent, int level) {
    using T = Value::Type;
    const OriginId o = v.origin();
    auto newline = [&](int depth) {
        if (indent >= 0) {
            out.append("\n" + std::string(static_cast<std::size_t>(indent * depth), ' '), o);
        }
    };
    const std::string_view item_separator = indent >= 0 ? "," : ", ";
    switch (v.type()) {
        case T::undefined:
            return std::unexpected(Error{"tojson: an undefined value is not JSON serializable"});
        case T::function:
            return std::unexpected(Error{"tojson: a function is not JSON serializable"});
        case T::none:
            out.append("null", o);
            return {};
        case T::boolean:
            out.append(v.as_bool() ? "true" : "false", o);
            return {};
        case T::integer:
            out.append(std::to_string(v.as_int()), o);
            return {};
        case T::real: {
            const double d = v.as_number();
            out.append(std::isnan(d)   ? "NaN"
                       : std::isinf(d) ? (d > 0 ? "Infinity" : "-Infinity")
                                       : python_float(d),
                       o);
            return {};
        }
        case T::string:
            append_json_string(out, v.as_string(),
                               v.as_string().origin.empty() ? o : v.as_string().origin.front());
            return {};
        case T::list: {
            const List& items = v.as_list();
            if (items.empty()) {
                out.append("[]", o);
                return {};
            }
            out.append("[", o);
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i > 0) {
                    out.append(item_separator, o);
                }
                newline(level + 1);
                if (auto ok = append_json(out, items[i], indent, level + 1); !ok) {
                    return ok;
                }
            }
            newline(level);
            out.append("]", o);
            return {};
        }
        case T::dict: {
            const auto& items = v.as_dict().items;
            if (items.empty()) {
                out.append("{}", o);
                return {};
            }
            out.append("{", o);
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i > 0) {
                    out.append(item_separator, o);
                }
                newline(level + 1);
                append_json_string(out, MarkedString(items[i].first, o), o);
                out.append(": ", o);
                if (auto ok = append_json(out, items[i].second, indent, level + 1); !ok) {
                    return ok;
                }
            }
            newline(level);
            out.append("}", o);
            return {};
        }
    }
    return {};
}

}  // namespace

MarkedString to_string(const Value& v) {
    using T = Value::Type;
    switch (v.type()) {
        case T::undefined:
            return {};
        case T::none:
            return {"None", v.origin()};
        case T::boolean:
            return {v.as_bool() ? "True" : "False", v.origin()};
        case T::integer:
            return {std::to_string(v.as_int()), v.origin()};
        case T::real:
            return {python_float(v.as_number()), v.origin()};
        case T::string:
            return v.as_string();
        case T::list:
        case T::dict: {
            MarkedString out;
            append_repr(out, v);
            return out;
        }
        case T::function:
            return {"<function>", kTemplate};
    }
    return {};
}

std::expected<MarkedString, Error> to_json(const Value& value, int indent) {
    MarkedString out;
    if (auto ok = append_json(out, value, indent, 0); !ok) {
        return std::unexpected(ok.error());
    }
    return out;
}

}  // namespace tunvord::chat
