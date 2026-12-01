#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Values in the template interpreter, which follow Python's rules (Jinja runs on Python), and the
// origin every piece of text carries.
//
// Origin is the point of input marking: each byte of every string records where it came from,
// as an index into an origin table. Index 0 means the template wrote it; any other index names a
// piece of input (which message, its role, which field). String operations keep the origin of
// every byte they copy, so text cut out of a user's message is still the user's.
namespace tunvord::chat {

using OriginId = std::uint32_t;
inline constexpr OriginId kTemplate = 0;

struct Origin {
    bool input = false;
    int message = -1;   // index into messages, or -1 for input outside them (tools, kwargs)
    std::string role;   // the message's role, when there is one
    std::string field;  // e.g. "content", "tool_calls.0.function.arguments", "tools.1"
};

struct Error {
    std::string message;
};

// Text with one origin per byte.
struct MarkedString {
    std::string text;
    std::vector<OriginId> origin;

    MarkedString() = default;
    MarkedString(std::string_view s, OriginId o) : text(s), origin(s.size(), o) {}

    void append(std::string_view s, OriginId o) {
        text += s;
        origin.insert(origin.end(), s.size(), o);
    }
    void append(const MarkedString& s) {
        text += s.text;
        origin.insert(origin.end(), s.origin.begin(), s.origin.end());
    }
    [[nodiscard]] MarkedString bytes(std::size_t begin, std::size_t end) const {
        MarkedString out;
        out.text = text.substr(begin, end - begin);
        out.origin.assign(origin.begin() + static_cast<std::ptrdiff_t>(begin),
                          origin.begin() + static_cast<std::ptrdiff_t>(end));
        return out;
    }
};

class Value;
using List = std::vector<Value>;
using Args = std::vector<Value>;
using Kwargs = std::vector<std::pair<std::string, Value>>;
using Function = std::function<std::expected<Value, Error>(Args&, Kwargs&)>;

// A dict that keeps insertion order, as Python's does (it decides tojson's key order).
struct Dict {
    std::vector<std::pair<std::string, Value>> items;
    [[nodiscard]] const Value* find(std::string_view key) const;
    Value* find(std::string_view key);
    void set(const std::string& key, Value value);
};

class Value {
  public:
    enum class Type : std::uint8_t { undefined, none, boolean, integer, real, string, list, dict, function };

    Value() = default;  // undefined
    static Value none(OriginId o = kTemplate);
    static Value boolean(bool b, OriginId o = kTemplate);
    static Value integer(std::int64_t i, OriginId o = kTemplate);
    static Value real(double d, OriginId o = kTemplate);
    static Value string(MarkedString s);
    static Value string(std::string_view s, OriginId o = kTemplate);
    static Value list(List items, OriginId o = kTemplate);
    static Value dict(Dict d, OriginId o = kTemplate);
    static Value function(Function f);

    [[nodiscard]] Type type() const noexcept { return type_; }
    [[nodiscard]] bool is(Type t) const noexcept { return type_ == t; }
    [[nodiscard]] bool is_number() const noexcept { return type_ == Type::integer || type_ == Type::real; }
    // Where a scalar or container came from; strings carry theirs per byte instead.
    [[nodiscard]] OriginId origin() const noexcept { return origin_; }

    [[nodiscard]] bool as_bool() const noexcept { return b_; }
    [[nodiscard]] std::int64_t as_int() const noexcept { return i_; }
    [[nodiscard]] double as_number() const noexcept {
        return type_ == Type::real ? d_ : static_cast<double>(i_);
    }
    [[nodiscard]] const MarkedString& as_string() const noexcept { return s_; }
    [[nodiscard]] const List& as_list() const noexcept { return *list_; }
    [[nodiscard]] const Dict& as_dict() const noexcept { return *dict_; }
    // Namespaces are dicts that `set ns.x = ...` writes to, so they are shared, not copied.
    [[nodiscard]] Dict& mutable_dict() const noexcept { return *dict_; }
    [[nodiscard]] const Function& as_function() const noexcept { return *function_; }

    // Python truthiness: empty strings, lists and dicts, zero, None and undefined are false.
    [[nodiscard]] bool truthy() const noexcept;

  private:
    Type type_ = Type::undefined;
    OriginId origin_ = kTemplate;
    bool b_ = false;
    std::int64_t i_ = 0;
    double d_ = 0;
    MarkedString s_;
    std::shared_ptr<List> list_;
    std::shared_ptr<Dict> dict_;
    std::shared_ptr<Function> function_;
};

// Python's == between two values (1 == 1.0, deep equality for lists and dicts).
[[nodiscard]] bool equal(const Value& a, const Value& b);

// str(value), as Jinja prints it: None, True, 1.5, ['a', 1], {'k': 'v'}; undefined prints as "".
// A string keeps its own origins; other output takes the value's origin.
[[nodiscard]] MarkedString to_string(const Value& value);

// json.dumps(value, ensure_ascii=False) with Python's formatting, byte for byte: separators ", "
// and ": ", or "," and ": " with newlines when indent >= 0. Keys and punctuation take the
// container's origin. Fails on undefined values and functions, as Python does.
[[nodiscard]] std::expected<MarkedString, Error> to_json(const Value& value, int indent = -1);

// Python's repr() of a float, which json.dumps also uses: the shortest digits that read back
// exactly, in scientific notation below 1e-4 and from 1e16 up.
[[nodiscard]] std::string python_float(double d);

}  // namespace tunvord::chat
