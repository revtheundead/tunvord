// The evaluator: runs a parsed template over its inputs with Python's semantics, as Jinja does,
// keeping the origin of every byte it outputs.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>

#include "ast.hpp"

namespace tunvord::chat {

namespace {

using T = Value::Type;
using Result = std::expected<Value, Error>;

std::unexpected<Error> fail(std::size_t line, const std::string& message) {
    return std::unexpected(Error{"template line " + std::to_string(line) + ": " + message});
}

std::string_view type_name(const Value& v) {
    switch (v.type()) {
        case T::undefined:
            return "undefined";
        case T::none:
            return "None";
        case T::boolean:
            return "bool";
        case T::integer:
            return "int";
        case T::real:
            return "float";
        case T::string:
            return "str";
        case T::list:
            return "list";
        case T::dict:
            return "dict";
        case T::function:
            return "function";
    }
    return "?";
}

// ---- Strings by code point ----------------------------------------------------------------------

// The byte offset where each code point starts, plus the end.
std::vector<std::size_t> code_points(const std::string& s) {
    std::vector<std::size_t> starts;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) {
            starts.push_back(i);
        }
    }
    starts.push_back(s.size());
    return starts;
}

std::uint32_t decode_at(const std::string& s, std::size_t i) {
    const auto b = static_cast<unsigned char>(s[i]);
    auto cont = [&](std::size_t k) {
        return i + k < s.size() ? static_cast<std::uint32_t>(s[i + k] & 0x3F) : 0U;
    };
    if (b < 0x80) {
        return b;
    }
    if (b < 0xE0) {
        return ((b & 0x1FU) << 6) | cont(1);
    }
    if (b < 0xF0) {
        return ((b & 0x0FU) << 12) | (cont(1) << 6) | cont(2);
    }
    return ((b & 0x07U) << 18) | (cont(1) << 12) | (cont(2) << 6) | cont(3);
}

// Python's str.isspace().
bool python_space(std::uint32_t cp) {
    return (cp >= 9 && cp <= 13) || (cp >= 28 && cp <= 32) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
}

// str.strip / lstrip / rstrip: with `chars` null, strip whitespace.
MarkedString strip(const MarkedString& s, const MarkedString* chars, bool left, bool right) {
    std::vector<std::uint32_t> set;
    if (chars != nullptr) {
        const auto cps = code_points(chars->text);
        for (std::size_t k = 0; k + 1 < cps.size(); ++k) {
            set.push_back(decode_at(chars->text, cps[k]));
        }
    }
    auto strippable = [&](std::uint32_t cp) {
        return chars == nullptr ? python_space(cp) : std::ranges::find(set, cp) != set.end();
    };
    const auto cps = code_points(s.text);
    std::size_t first = 0;
    std::size_t last = cps.size() - 1;  // index into cps of the end
    if (left) {
        while (first < last && strippable(decode_at(s.text, cps[first]))) {
            ++first;
        }
    }
    if (right) {
        while (last > first && strippable(decode_at(s.text, cps[last - 1]))) {
            --last;
        }
    }
    return s.bytes(cps[first], cps[last]);
}

std::string ascii_case(std::string s, bool upper) {
    for (char& c : s) {
        if (upper && c >= 'a' && c <= 'z') {
            c = static_cast<char>(c - 'a' + 'A');
        } else if (!upper && c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}

MarkedString with_text(const MarkedString& s, std::string text) {
    MarkedString out = s;
    out.text = std::move(text);
    return out;
}

// Python's slice rules over n items: the indices a[start:stop:step] selects.
std::expected<std::vector<std::size_t>, Error> slice_indices(std::size_t n, const Value& start,
                                                             const Value& stop, const Value& step,
                                                             std::size_t line) {
    auto as_index = [](const Value& v) -> std::optional<std::int64_t> {
        if (v.is(T::integer) || v.is(T::boolean)) {
            return v.is(T::boolean) ? (v.as_bool() ? 1 : 0) : v.as_int();
        }
        return std::nullopt;
    };
    for (const Value* v : {&start, &stop, &step}) {
        if (!v->is(T::undefined) && !v->is(T::none) && !as_index(*v)) {
            return fail(line, "slice indices must be integers");
        }
    }
    const auto len = static_cast<std::int64_t>(n);
    const std::int64_t st = as_index(step).value_or(1);
    if (st == 0) {
        return fail(line, "slice step cannot be zero");
    }
    auto resolve = [&](const Value& v, std::int64_t fallback, std::int64_t low, std::int64_t high) {
        auto i = as_index(v);
        if (!i) {
            return fallback;
        }
        std::int64_t x = *i < 0 ? *i + len : *i;
        return std::clamp(x, low, high);
    };
    std::vector<std::size_t> out;
    if (st > 0) {
        const std::int64_t a = resolve(start, 0, 0, len);
        const std::int64_t b = resolve(stop, len, 0, len);
        for (std::int64_t i = a; i < b; i += st) {
            out.push_back(static_cast<std::size_t>(i));
        }
    } else {
        const std::int64_t a = resolve(start, len - 1, -1, len - 1);
        const std::int64_t b = resolve(stop, -1, -1, len - 1);
        for (std::int64_t i = a; i > b; i += st) {
            out.push_back(static_cast<std::size_t>(i));
        }
    }
    return out;
}

std::optional<std::int64_t> checked(std::int64_t a, std::int64_t b, char op) {
    std::int64_t r = 0;
    bool overflow = false;
    switch (op) {
        case '+':
            overflow = __builtin_add_overflow(a, b, &r);
            break;
        case '-':
            overflow = __builtin_sub_overflow(a, b, &r);
            break;
        case '*':
            overflow = __builtin_mul_overflow(a, b, &r);
            break;
        default:
            return std::nullopt;
    }
    return overflow ? std::nullopt : std::optional(r);
}

// ---- The evaluator ------------------------------------------------------------------------------

enum class Flow : std::uint8_t { normal, break_, continue_ };

class Renderer {
  public:
    Renderer(const Template::Program& program, const Inputs& inputs)
        : program_(program), inputs_(inputs), limits_(program.limits) {
        frames_.emplace_back();
    }

    std::expected<Rendered, Error> run() {
        auto flow = exec(program_.body);
        if (!flow) {
            return std::unexpected(flow.error());
        }
        return Rendered{std::move(out_), inputs_.origins()};
    }

  private:
    // ---- statements ----

    std::expected<Flow, Error> exec(const Body& body) {
        for (const Stmt& s : body) {
            auto flow = exec(s);
            if (!flow || *flow != Flow::normal) {
                return flow;
            }
        }
        return Flow::normal;
    }

    std::expected<void, Error> emit(const MarkedString& s, std::size_t line) {
        if (out_.text.size() + s.text.size() > limits_.max_output) {
            return fail(
                line, "output is longer than the limit of " + std::to_string(limits_.max_output) + " bytes");
        }
        out_.append(s);
        return {};
    }

    std::expected<Flow, Error> exec(const Stmt& s) {
        if (++steps_ > limits_.max_steps) {
            return fail(s.line,
                        "the template ran for more than " + std::to_string(limits_.max_steps) + " steps");
        }
        switch (s.kind) {
            case Stmt::Kind::text: {
                if (auto ok = emit(MarkedString(s.text, kTemplate), s.line); !ok) {
                    return std::unexpected(ok.error());
                }
                return Flow::normal;
            }
            case Stmt::Kind::output: {
                auto v = eval(*s.expr);
                if (!v) {
                    return std::unexpected(v.error());
                }
                if (auto ok = emit(to_string(*v), s.line); !ok) {
                    return std::unexpected(ok.error());
                }
                return Flow::normal;
            }
            case Stmt::Kind::if_: {
                for (const auto& [condition, body] : s.branches) {
                    auto c = eval(*condition);
                    if (!c) {
                        return std::unexpected(c.error());
                    }
                    if (c->truthy()) {
                        return exec(body);
                    }
                }
                return exec(s.else_body);
            }
            case Stmt::Kind::for_:
                return exec_for(s);
            case Stmt::Kind::set: {
                auto v = eval(*s.expr);
                if (!v) {
                    return std::unexpected(v.error());
                }
                if (s.attribute.empty()) {
                    frames_.back().set(s.targets[0], std::move(*v));
                    return Flow::normal;
                }
                const Value ns = lookup(s.targets[0]);
                if (!ns.is(T::dict)) {
                    return fail(s.line, "can only set attributes of a namespace(), not of " +
                                            std::string(type_name(ns)));
                }
                ns.mutable_dict().set(s.attribute, std::move(*v));
                return Flow::normal;
            }
            case Stmt::Kind::break_:
                return Flow::break_;
            case Stmt::Kind::continue_:
                return Flow::continue_;
        }
        return Flow::normal;
    }

    std::expected<List, Error> iterate(const Value& v, std::size_t line) {
        switch (v.type()) {
            case T::undefined:
                return List{};
            case T::list:
                return v.as_list();
            case T::dict: {
                List keys;
                for (const auto& item : v.as_dict().items) {
                    keys.push_back(Value::string(item.first, v.origin()));
                }
                return keys;
            }
            case T::string: {
                List chars;
                const auto cps = code_points(v.as_string().text);
                for (std::size_t k = 0; k + 1 < cps.size(); ++k) {
                    chars.push_back(Value::string(v.as_string().bytes(cps[k], cps[k + 1])));
                }
                return chars;
            }
            default:
                return fail(line, std::string(type_name(v)) + " is not iterable");
        }
    }

    std::expected<void, Error> bind_targets(Dict& frame, const std::vector<std::string>& targets,
                                            const Value& item, std::size_t line) {
        if (targets.size() == 1) {
            frame.set(targets[0], item);
            return {};
        }
        if (!item.is(T::list) || item.as_list().size() != targets.size()) {
            return fail(line, "cannot unpack " + std::string(type_name(item)) + " into " +
                                  std::to_string(targets.size()) + " loop variables");
        }
        for (std::size_t k = 0; k < targets.size(); ++k) {
            frame.set(targets[k], item.as_list()[k]);
        }
        return {};
    }

    std::expected<Flow, Error> exec_for(const Stmt& s) {
        auto iterable = eval(*s.expr);
        if (!iterable) {
            return std::unexpected(iterable.error());
        }
        auto all = iterate(*iterable, s.line);
        if (!all) {
            return std::unexpected(all.error());
        }
        // `for x in y if f` filters before the loop, so loop.length and loop.last count kept items.
        List items;
        for (const Value& item : *all) {
            if (s.filter) {
                frames_.emplace_back();
                auto bound = bind_targets(frames_.back(), s.targets, item, s.line);
                auto keep = bound ? eval(*s.filter) : Result(std::unexpected(bound.error()));
                frames_.pop_back();
                if (!keep) {
                    return std::unexpected(keep.error());
                }
                if (!keep->truthy()) {
                    continue;
                }
            }
            items.push_back(item);
        }
        if (items.empty()) {
            return exec(s.else_body);
        }
        if (frames_.size() > limits_.max_depth) {
            return fail(s.line, "loops nested too deeply");
        }
        const auto n = static_cast<std::int64_t>(items.size());
        for (std::int64_t i = 0; i < n; ++i) {
            const auto u = static_cast<std::size_t>(i);
            Dict loop;
            loop.set("index", Value::integer(i + 1));
            loop.set("index0", Value::integer(i));
            loop.set("revindex", Value::integer(n - i));
            loop.set("revindex0", Value::integer(n - i - 1));
            loop.set("first", Value::boolean(i == 0));
            loop.set("last", Value::boolean(i == n - 1));
            loop.set("length", Value::integer(n));
            loop.set("previtem", i > 0 ? items[u - 1] : Value());
            loop.set("nextitem", i + 1 < n ? items[u + 1] : Value());
            loop.set("cycle", Value::function([i](Args& args, Kwargs&) -> Result {
                         if (args.empty()) {
                             return std::unexpected(Error{"loop.cycle needs at least one value"});
                         }
                         return args[static_cast<std::size_t>(i) % args.size()];
                     }));
            // Each iteration gets a fresh scope, so `set` inside a loop doesn't leak out of it.
            frames_.emplace_back();
            frames_.back().set("loop", Value::dict(std::move(loop)));
            auto bound = bind_targets(frames_.back(), s.targets, items[u], s.line);
            auto flow = bound ? exec(s.body) : std::expected<Flow, Error>(std::unexpected(bound.error()));
            frames_.pop_back();
            if (!flow) {
                return flow;
            }
            if (*flow == Flow::break_) {
                break;
            }
        }
        return Flow::normal;
    }

    // ---- names ----

    Value lookup(const std::string& name) {
        for (auto frame = frames_.rbegin(); frame != frames_.rend(); ++frame) {
            if (const Value* v = frame->find(name)) {
                return *v;
            }
        }
        if (const Value* v = inputs_.values().find(name)) {
            return *v;
        }
        return global(name);
    }

    // The functions a template may call: Jinja's range, dict and namespace, and transformers'
    // raise_exception and strftime_now. Nothing else is reachable.
    Value global(const std::string& name) {
        if (name == "range") {
            return Value::function([](Args& args, Kwargs&) -> Result {
                std::int64_t start = 0;
                std::int64_t stop = 0;
                std::int64_t step = 1;
                for (const Value& a : args) {
                    if (!a.is(T::integer)) {
                        return std::unexpected(Error{"range() takes integers"});
                    }
                }
                if (args.size() == 1) {
                    stop = args[0].as_int();
                } else if (args.size() == 2 || args.size() == 3) {
                    start = args[0].as_int();
                    stop = args[1].as_int();
                    step = args.size() == 3 ? args[2].as_int() : 1;
                } else {
                    return std::unexpected(Error{"range() takes one to three arguments"});
                }
                if (step == 0) {
                    return std::unexpected(Error{"range() step must not be zero"});
                }
                List out;
                for (std::int64_t i = start; step > 0 ? i < stop : i > stop; i += step) {
                    if (out.size() >= 100'000) {
                        return std::unexpected(Error{"range() is limited to 100000 items"});
                    }
                    out.push_back(Value::integer(i));
                }
                return Value::list(std::move(out));
            });
        }
        if (name == "namespace" || name == "dict") {
            return Value::function([](Args& args, Kwargs& kwargs) -> Result {
                Dict d;
                if (!args.empty()) {
                    if (args.size() > 1 || !args[0].is(T::dict)) {
                        return std::unexpected(Error{"namespace() and dict() take one dict and keywords"});
                    }
                    d = args[0].as_dict();
                }
                for (auto& [k, v] : kwargs) {
                    d.set(k, v);
                }
                return Value::dict(std::move(d));
            });
        }
        if (name == "raise_exception") {
            return Value::function([](Args& args, Kwargs&) -> Result {
                return std::unexpected(Error{"the template raised an error: " +
                                             (args.empty() ? std::string() : to_string(args[0]).text)});
            });
        }
        if (name == "strftime_now") {
            return Value::function([this](Args& args, Kwargs&) -> Result {
                if (args.size() != 1 || !args[0].is(T::string)) {
                    return std::unexpected(Error{"strftime_now() takes one format string"});
                }
                std::array<char, 256> buf{};
                const std::tm now = inputs_.now();
                const std::size_t n =
                    std::strftime(buf.data(), buf.size(), args[0].as_string().text.c_str(), &now);
                return Value::string(std::string_view(buf.data(), n));
            });
        }
        return {};
    }

    // ---- expressions ----

    Result eval(const Expr& e) {
        if (++steps_ > limits_.max_steps) {
            return fail(e.line,
                        "the template ran for more than " + std::to_string(limits_.max_steps) + " steps");
        }
        if (++depth_ > limits_.max_depth * 4) {
            --depth_;
            return fail(e.line, "expression nested too deeply");
        }
        auto result = eval_inner(e);
        --depth_;
        return result;
    }

    std::expected<std::pair<Args, Kwargs>, Error> arguments(const Expr& e) {
        Args args;
        Kwargs kwargs;
        for (const auto& a : e.args) {
            auto v = eval(*a);
            if (!v) {
                return std::unexpected(v.error());
            }
            args.push_back(std::move(*v));
        }
        for (const auto& [k, a] : e.kwargs) {
            auto v = eval(*a);
            if (!v) {
                return std::unexpected(v.error());
            }
            kwargs.emplace_back(k, std::move(*v));
        }
        return std::pair{std::move(args), std::move(kwargs)};
    }

    Result eval_inner(const Expr& e) {
        switch (e.kind) {
            case Expr::Kind::literal:
                return e.value;
            case Expr::Kind::name:
                return lookup(e.name);
            case Expr::Kind::attribute: {
                auto target = eval(*e.a);
                if (!target) {
                    return target;
                }
                return attribute(*target, e.name, e.line);
            }
            case Expr::Kind::item: {
                auto target = eval(*e.a);
                auto key = target ? eval(*e.b) : target;
                if (!key) {
                    return key;
                }
                return item(*target, *key, e.line);
            }
            case Expr::Kind::slice:
                return slice(e);
            case Expr::Kind::call: {
                auto callee = eval(*e.a);
                if (!callee) {
                    return callee;
                }
                if (!callee->is(T::function)) {
                    return fail(e.line, std::string(type_name(*callee)) + " is not callable");
                }
                auto args = arguments(e);
                if (!args) {
                    return std::unexpected(args.error());
                }
                auto r = callee->as_function()(args->first, args->second);
                if (!r) {
                    return fail(e.line, r.error().message);
                }
                return r;
            }
            case Expr::Kind::filter: {
                auto value = eval(*e.a);
                auto args = value ? arguments(e) : std::unexpected(value.error());
                if (!args) {
                    return std::unexpected(args.error());
                }
                return filter(e.name, *value, args->first, args->second, e.line);
            }
            case Expr::Kind::test: {
                auto value = eval(*e.a);
                auto args = value ? arguments(e) : std::unexpected(value.error());
                if (!args) {
                    return std::unexpected(args.error());
                }
                auto r = test(e.name, *value, args->first, e.line);
                if (!r) {
                    return std::unexpected(r.error());
                }
                return Value::boolean(*r != e.negate);
            }
            case Expr::Kind::unary: {
                auto v = eval(*e.a);
                if (!v) {
                    return v;
                }
                if (e.name == "not") {
                    return Value::boolean(!v->truthy());
                }
                if (v->is(T::integer) || v->is(T::boolean)) {
                    const std::int64_t i = v->is(T::boolean) ? (v->as_bool() ? 1 : 0) : v->as_int();
                    if (e.name == "-" && i == std::numeric_limits<std::int64_t>::min()) {
                        return fail(e.line, "integer overflow");
                    }
                    return Value::integer(e.name == "-" ? -i : i, v->origin());
                }
                if (v->is(T::real)) {
                    return Value::real(e.name == "-" ? -v->as_number() : v->as_number(), v->origin());
                }
                return fail(e.line,
                            "bad operand type for unary " + e.name + ": " + std::string(type_name(*v)));
            }
            case Expr::Kind::binary: {
                auto a = eval(*e.a);
                auto b = a ? eval(*e.b) : a;
                if (!b) {
                    return b;
                }
                return binary(e.name, *a, *b, e.line);
            }
            case Expr::Kind::compare: {
                auto a = eval(*e.a);
                auto b = a ? eval(*e.b) : a;
                if (!b) {
                    return b;
                }
                auto r = compare(e.name, *a, *b, e.line);
                if (!r) {
                    return std::unexpected(r.error());
                }
                return Value::boolean(*r);
            }
            case Expr::Kind::and_: {
                auto a = eval(*e.a);
                if (!a || !a->truthy()) {
                    return a;
                }
                return eval(*e.b);
            }
            case Expr::Kind::or_: {
                auto a = eval(*e.a);
                if (!a || a->truthy()) {
                    return a;
                }
                return eval(*e.b);
            }
            case Expr::Kind::conditional: {
                auto condition = eval(*e.b);
                if (!condition) {
                    return condition;
                }
                if (condition->truthy()) {
                    return eval(*e.a);
                }
                return e.c ? eval(*e.c) : Result(Value());
            }
            case Expr::Kind::list: {
                List items;
                for (const auto& a : e.args) {
                    auto v = eval(*a);
                    if (!v) {
                        return v;
                    }
                    items.push_back(std::move(*v));
                }
                return Value::list(std::move(items));
            }
            case Expr::Kind::dict: {
                Dict d;
                for (std::size_t k = 0; k + 1 < e.args.size(); k += 2) {
                    auto key = eval(*e.args[k]);
                    auto value = key ? eval(*e.args[k + 1]) : key;
                    if (!value) {
                        return value;
                    }
                    if (!key->is(T::string)) {
                        return fail(e.line, "dict keys must be strings");
                    }
                    d.set(key->as_string().text, std::move(*value));
                }
                return Value::dict(std::move(d));
            }
        }
        return Value();
    }

    // obj.name: Jinja tries the Python attribute first, then the item. Dicts and strings have
    // the methods templates use; any other attribute of a dict is its key.
    Result attribute(const Value& obj, const std::string& name, std::size_t line) {
        if (obj.is(T::undefined)) {
            return fail(line, "cannot read '" + name + "' of an undefined value");
        }
        if (obj.is(T::dict)) {
            if (name == "items" || name == "keys" || name == "values" || name == "get") {
                return dict_method(obj, name);
            }
            const Value* v = obj.as_dict().find(name);
            return v != nullptr ? *v : Value();
        }
        if (obj.is(T::string)) {
            return string_method(obj, name, line);
        }
        return Value();
    }

    Result item(const Value& obj, const Value& key, std::size_t line) {
        if (obj.is(T::undefined)) {
            return fail(line, "cannot index an undefined value");
        }
        if (obj.is(T::dict) && key.is(T::string)) {
            const Value* v = obj.as_dict().find(key.as_string().text);
            return v != nullptr ? *v : Value();
        }
        if ((obj.is(T::list) || obj.is(T::string)) && (key.is(T::integer) || key.is(T::boolean))) {
            const std::int64_t raw = key.is(T::boolean) ? (key.as_bool() ? 1 : 0) : key.as_int();
            if (obj.is(T::list)) {
                const auto n = static_cast<std::int64_t>(obj.as_list().size());
                const std::int64_t i = raw < 0 ? raw + n : raw;
                return i >= 0 && i < n ? obj.as_list()[static_cast<std::size_t>(i)] : Value();
            }
            const MarkedString& s = obj.as_string();
            const auto cps = code_points(s.text);
            const auto n = static_cast<std::int64_t>(cps.size() - 1);
            const std::int64_t i = raw < 0 ? raw + n : raw;
            if (i < 0 || i >= n) {
                return Value();
            }
            const auto u = static_cast<std::size_t>(i);
            return Value::string(s.bytes(cps[u], cps[u + 1]));
        }
        if (key.is(T::string)) {
            return attribute(obj, key.as_string().text, line);
        }
        return Value();
    }

    Result slice(const Expr& e) {
        auto target = eval(*e.a);
        if (!target) {
            return target;
        }
        std::array<Value, 3> parts;
        const std::array<const ExprPtr*, 3> exprs = {&e.b, &e.c, &e.d};
        for (std::size_t k = 0; k < 3; ++k) {
            if (*exprs[k]) {
                auto v = eval(**exprs[k]);
                if (!v) {
                    return v;
                }
                parts[k] = std::move(*v);
            }
        }
        if (target->is(T::list)) {
            auto indices = slice_indices(target->as_list().size(), parts[0], parts[1], parts[2], e.line);
            if (!indices) {
                return std::unexpected(indices.error());
            }
            List out;
            for (std::size_t i : *indices) {
                out.push_back(target->as_list()[i]);
            }
            return Value::list(std::move(out), target->origin());
        }
        if (target->is(T::string)) {
            const MarkedString& s = target->as_string();
            const auto cps = code_points(s.text);
            auto indices = slice_indices(cps.size() - 1, parts[0], parts[1], parts[2], e.line);
            if (!indices) {
                return std::unexpected(indices.error());
            }
            MarkedString out;
            for (std::size_t i : *indices) {
                out.append(s.bytes(cps[i], cps[i + 1]));
            }
            return Value::string(std::move(out));
        }
        if (target->is(T::undefined)) {
            return fail(e.line, "cannot slice an undefined value");
        }
        return fail(e.line, std::string(type_name(*target)) + " cannot be sliced");
    }

    // ---- operators ----

    Result binary(const std::string& op, const Value& a, const Value& b, std::size_t line) {
        auto is_int = [](const Value& v) { return v.is(T::integer) || v.is(T::boolean); };
        auto int_of = [](const Value& v) { return v.is(T::boolean) ? (v.as_bool() ? 1 : 0) : v.as_int(); };
        auto num = [&](const Value& v) {
            return v.is(T::boolean) ? static_cast<double>(int_of(v)) : v.as_number();
        };
        auto numeric = [&](const Value& v) { return v.is_number() || v.is(T::boolean); };
        auto unsupported = [&]() {
            return fail(line, "unsupported operand types for " + op + ": " + std::string(type_name(a)) +
                                  " and " + std::string(type_name(b)));
        };
        if (op == "~") {
            MarkedString s = to_string(a);
            s.append(to_string(b));
            return Value::string(std::move(s));
        }
        if (a.is(T::undefined) || b.is(T::undefined)) {
            return fail(line, "an undefined value can't be used with " + op);
        }
        if (op == "+") {
            if (a.is(T::string) && b.is(T::string)) {
                MarkedString s = a.as_string();
                s.append(b.as_string());
                return Value::string(std::move(s));
            }
            if (a.is(T::list) && b.is(T::list)) {
                List items = a.as_list();
                items.insert(items.end(), b.as_list().begin(), b.as_list().end());
                return Value::list(std::move(items), a.origin());
            }
        }
        if (op == "*" && ((a.is(T::string) || a.is(T::list)) && is_int(b))) {
            const std::int64_t times = int_of(b);
            if (times > 0 && (a.is(T::string) ? a.as_string().text.size() : a.as_list().size()) *
                                     static_cast<std::size_t>(times) >
                                 limits_.max_output) {
                return fail(line, "repetition is longer than the output limit");
            }
            if (a.is(T::string)) {
                MarkedString s;
                for (std::int64_t k = 0; k < times; ++k) {
                    s.append(a.as_string());
                }
                return Value::string(std::move(s));
            }
            List items;
            for (std::int64_t k = 0; k < times; ++k) {
                items.insert(items.end(), a.as_list().begin(), a.as_list().end());
            }
            return Value::list(std::move(items), a.origin());
        }
        if (!numeric(a) || !numeric(b)) {
            return unsupported();
        }
        const OriginId o = a.origin() != kTemplate ? a.origin() : b.origin();
        if (is_int(a) && is_int(b)) {
            const std::int64_t x = int_of(a);
            const std::int64_t y = int_of(b);
            if (op == "+" || op == "-" || op == "*") {
                auto r = checked(x, y, op[0]);
                if (!r) {
                    return fail(line, "integer overflow");
                }
                return Value::integer(*r, o);
            }
            if (op == "//" || op == "%") {
                if (y == 0) {
                    return fail(line, "integer division or modulo by zero");
                }
                // Python rounds the quotient down and gives the remainder the divisor's sign.
                std::int64_t q = x / y;
                std::int64_t r = x % y;
                if (r != 0 && ((r < 0) != (y < 0))) {
                    --q;
                    r += y;
                }
                return Value::integer(op == "//" ? q : r, o);
            }
            if (op == "**" && y >= 0) {
                std::int64_t r = 1;
                for (std::int64_t k = 0; k < y; ++k) {
                    auto next = checked(r, x, '*');
                    if (!next) {
                        return fail(line, "integer overflow");
                    }
                    r = *next;
                }
                return Value::integer(r, o);
            }
        }
        const double x = num(a);
        const double y = num(b);
        if (op == "+") {
            return Value::real(x + y, o);
        }
        if (op == "-") {
            return Value::real(x - y, o);
        }
        if (op == "*") {
            return Value::real(x * y, o);
        }
        if (op == "/" || op == "//" || op == "%") {
            if (y == 0) {
                return fail(line, "division by zero");
            }
            if (op == "/") {
                return Value::real(x / y, o);
            }
            const double q = std::floor(x / y);
            return Value::real(op == "//" ? q : x - q * y, o);
        }
        if (op == "**") {
            return Value::real(std::pow(x, y), o);
        }
        return unsupported();
    }

    std::expected<bool, Error> compare(const std::string& op, const Value& a, const Value& b,
                                       std::size_t line) {
        if (op == "==") {
            return equal(a, b);
        }
        if (op == "!=") {
            return !equal(a, b);
        }
        if (op == "in" || op == "not in") {
            bool found = false;
            if (b.is(T::string) && a.is(T::string)) {
                found = b.as_string().text.find(a.as_string().text) != std::string::npos;
            } else if (b.is(T::list)) {
                found = std::ranges::any_of(b.as_list(), [&](const Value& x) { return equal(a, x); });
            } else if (b.is(T::dict) && a.is(T::string)) {
                found = b.as_dict().find(a.as_string().text) != nullptr;
            } else if (!b.is(T::undefined)) {
                return fail(
                    line, "'in' needs a string, list or dict on its right, not " + std::string(type_name(b)));
            }
            return op == "in" ? found : !found;
        }
        auto numeric = [](const Value& v) { return v.is_number() || v.is(T::boolean); };
        int order = 0;
        if (numeric(a) && numeric(b)) {
            auto num = [](const Value& v) {
                return v.is(T::boolean) ? (v.as_bool() ? 1.0 : 0.0) : v.as_number();
            };
            if (a.is(T::integer) && b.is(T::integer)) {
                order = a.as_int() < b.as_int() ? -1 : a.as_int() > b.as_int() ? 1 : 0;
            } else {
                order = num(a) < num(b) ? -1 : num(a) > num(b) ? 1 : 0;
            }
        } else if (a.is(T::string) && b.is(T::string)) {
            order = a.as_string().text.compare(b.as_string().text);
        } else {
            return fail(line, "'" + op + "' is not supported between " + std::string(type_name(a)) + " and " +
                                  std::string(type_name(b)));
        }
        if (op == "<") {
            return order < 0;
        }
        if (op == ">") {
            return order > 0;
        }
        if (op == "<=") {
            return order <= 0;
        }
        return order >= 0;
    }

    // ---- methods ----

    static Value dict_method(const Value& receiver, const std::string& method) {
        // The receiver and method name are shared, not copied, so copying the function can't throw.
        auto bound = std::make_shared<const std::pair<Value, std::string>>(receiver, method);
        return Value::function([bound](Args& args, Kwargs&) -> Result {
            const auto& [obj, name] = *bound;
            const Dict& d = obj.as_dict();
            if (name == "get") {
                if (args.empty() || !args[0].is(T::string)) {
                    return std::unexpected(Error{"dict.get() takes a string key"});
                }
                const Value* v = d.find(args[0].as_string().text);
                return v != nullptr ? *v : (args.size() > 1 ? args[1] : Value::none());
            }
            List out;
            for (const auto& [k, v] : d.items) {
                Value key = Value::string(k, obj.origin());
                if (name == "keys") {
                    out.push_back(key);
                } else if (name == "values") {
                    out.push_back(v);
                } else {
                    out.push_back(Value::list({key, v}, obj.origin()));
                }
            }
            return Value::list(std::move(out), obj.origin());
        });
    }

    Result string_method(const Value& receiver, const std::string& method, std::size_t line) {
        static const std::array<std::string_view, 22> kMethods = {
            "startswith", "endswith", "split",   "rsplit",     "strip",   "lstrip", "rstrip", "upper",
            "lower",      "replace",  "title",   "capitalize", "find",    "rfind",  "count",  "join",
            "isdigit",    "isalpha",  "isspace", "islower",    "isupper", "isalnum"};
        if (std::ranges::find(kMethods, method) == kMethods.end()) {
            (void)line;
            return Value();
        }
        auto bound = std::make_shared<const std::pair<Value, std::string>>(receiver, method);
        return Value::function([bound](Args& args, Kwargs& kwargs) -> Result {
            const auto& [obj, name] = *bound;
            const MarkedString& s = obj.as_string();
            auto arg = [&](std::size_t k, std::string_view key) -> const Value* {
                if (k < args.size()) {
                    return &args[k];
                }
                for (auto& [n, v] : kwargs) {
                    if (n == key) {
                        return &v;
                    }
                }
                return nullptr;
            };
            auto string_arg = [&](std::size_t k, std::string_view key) -> const MarkedString* {
                const Value* v = arg(k, key);
                return v != nullptr && v->is(T::string) ? &v->as_string() : nullptr;
            };
            if (name == "startswith" || name == "endswith") {
                const Value* p = arg(0, "prefix");
                if (p == nullptr) {
                    return std::unexpected(Error{name + "() takes a string or a list of strings"});
                }
                std::vector<std::string> options;
                if (p->is(T::string)) {
                    options.push_back(p->as_string().text);
                } else if (p->is(T::list)) {
                    for (const Value& v : p->as_list()) {
                        if (!v.is(T::string)) {
                            return std::unexpected(Error{name + "() takes a string or a list of strings"});
                        }
                        options.push_back(v.as_string().text);
                    }
                } else {
                    return std::unexpected(Error{name + "() takes a string or a list of strings"});
                }
                const bool start = name == "startswith";
                return Value::boolean(std::ranges::any_of(options, [&](const std::string& o) {
                    return start ? s.text.starts_with(o) : s.text.ends_with(o);
                }));
            }
            if (name == "strip" || name == "lstrip" || name == "rstrip") {
                const Value* c = arg(0, "chars");
                if (c != nullptr && !c->is(T::string) && !c->is(T::none)) {
                    return std::unexpected(Error{name + "() takes a string"});
                }
                const MarkedString* chars = c != nullptr && c->is(T::string) ? &c->as_string() : nullptr;
                return Value::string(strip(s, chars, name != "rstrip", name != "lstrip"));
            }
            if (name == "split" || name == "rsplit") {
                const MarkedString* sep = string_arg(0, "sep");
                const Value* max = arg(1, "maxsplit");
                std::int64_t limit = max != nullptr && max->is(T::integer) ? max->as_int() : -1;
                List parts;
                if (sep != nullptr) {
                    if (sep->text.empty()) {
                        return std::unexpected(Error{"empty separator"});
                    }
                    std::vector<std::size_t> cuts;  // byte offsets where separators start
                    if (name == "split") {
                        for (std::size_t at = s.text.find(sep->text); at != std::string::npos && limit != 0;
                             at = s.text.find(sep->text, at + sep->text.size()), --limit) {
                            cuts.push_back(at);
                        }
                    } else {
                        std::size_t end = s.text.size();
                        while (limit != 0 && end >= sep->text.size()) {
                            const std::size_t at = s.text.rfind(sep->text, end - sep->text.size());
                            if (at == std::string::npos) {
                                break;
                            }
                            cuts.insert(cuts.begin(), at);
                            end = at;
                            --limit;
                        }
                    }
                    std::size_t from = 0;
                    for (std::size_t at : cuts) {
                        parts.push_back(Value::string(s.bytes(from, at)));
                        from = at + sep->text.size();
                    }
                    parts.push_back(Value::string(s.bytes(from, s.text.size())));
                    return Value::list(std::move(parts));
                }
                // No separator: runs of whitespace separate, and empty pieces are dropped.
                const auto cps = code_points(s.text);
                std::size_t k = 0;
                while (k + 1 < cps.size()) {
                    while (k + 1 < cps.size() && python_space(decode_at(s.text, cps[k]))) {
                        ++k;
                    }
                    if (k + 1 >= cps.size()) {
                        break;
                    }
                    std::size_t j = k;
                    if (limit == 0) {
                        j = cps.size() - 1;
                        MarkedString rest = strip(s.bytes(cps[k], cps[j]), nullptr, false, true);
                        parts.push_back(Value::string(std::move(rest)));
                        break;
                    }
                    while (j + 1 < cps.size() && !python_space(decode_at(s.text, cps[j]))) {
                        ++j;
                    }
                    parts.push_back(Value::string(s.bytes(cps[k], cps[j])));
                    k = j;
                    --limit;
                }
                return Value::list(std::move(parts));
            }
            if (name == "upper" || name == "lower") {
                return Value::string(with_text(s, ascii_case(s.text, name == "upper")));
            }
            if (name == "title" || name == "capitalize") {
                std::string t = ascii_case(s.text, false);
                bool start = true;
                for (char& c : t) {
                    const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
                    if (letter && start && c >= 'a') {
                        c = static_cast<char>(c - 'a' + 'A');
                    }
                    start = name == "title" ? !letter : false;
                }
                return Value::string(with_text(s, t));
            }
            if (name == "replace") {
                const MarkedString* old = string_arg(0, "old");
                const MarkedString* replacement = string_arg(1, "new");
                const Value* count = arg(2, "count");
                if (old == nullptr || replacement == nullptr || old->text.empty()) {
                    return std::unexpected(Error{"replace() takes a non-empty old string and a new string"});
                }
                std::int64_t left = count != nullptr && count->is(T::integer) ? count->as_int() : -1;
                MarkedString out;
                std::size_t from = 0;
                for (std::size_t at = s.text.find(old->text); at != std::string::npos && left != 0;
                     at = s.text.find(old->text, from), --left) {
                    out.append(s.bytes(from, at));
                    out.append(*replacement);
                    from = at + old->text.size();
                }
                out.append(s.bytes(from, s.text.size()));
                return Value::string(std::move(out));
            }
            if (name == "find" || name == "rfind" || name == "count") {
                const MarkedString* sub = string_arg(0, "sub");
                if (sub == nullptr) {
                    return std::unexpected(Error{name + "() takes a string"});
                }
                if (name == "count") {
                    std::int64_t n = 0;
                    if (sub->text.empty()) {
                        return Value::integer(static_cast<std::int64_t>(code_points(s.text).size()));
                    }
                    for (std::size_t at = s.text.find(sub->text); at != std::string::npos;
                         at = s.text.find(sub->text, at + sub->text.size())) {
                        ++n;
                    }
                    return Value::integer(n);
                }
                const std::size_t at = name == "find" ? s.text.find(sub->text) : s.text.rfind(sub->text);
                if (at == std::string::npos) {
                    return Value::integer(-1);
                }
                const auto cps = code_points(s.text);
                return Value::integer(
                    static_cast<std::int64_t>(std::ranges::lower_bound(cps, at) - cps.begin()));
            }
            if (name == "join") {
                const Value* items = arg(0, "iterable");
                if (items == nullptr || !items->is(T::list)) {
                    return std::unexpected(Error{"join() takes a list of strings"});
                }
                MarkedString out;
                bool first = true;
                for (const Value& v : items->as_list()) {
                    if (!v.is(T::string)) {
                        return std::unexpected(Error{"join() takes a list of strings"});
                    }
                    if (!first) {
                        out.append(s);
                    }
                    first = false;
                    out.append(v.as_string());
                }
                return Value::string(std::move(out));
            }
            // The is...() tests, over ASCII.
            if (s.text.empty()) {
                return Value::boolean(false);
            }
            bool all = true;
            bool any_cased = false;
            for (char c : s.text) {
                const bool digit = c >= '0' && c <= '9';
                const bool lower = c >= 'a' && c <= 'z';
                const bool upper = c >= 'A' && c <= 'Z';
                const bool space = c == ' ' || (c >= '\t' && c <= '\r');
                any_cased = any_cased || lower || upper;
                if (name == "isdigit") {
                    all = all && digit;
                } else if (name == "isalpha") {
                    all = all && (lower || upper);
                } else if (name == "isalnum") {
                    all = all && (lower || upper || digit);
                } else if (name == "isspace") {
                    all = all && space;
                } else if (name == "islower") {
                    all = all && !upper;
                } else {
                    all = all && !lower;
                }
            }
            if (name == "islower" || name == "isupper") {
                all = all && any_cased;
            }
            return Value::boolean(all);
        });
    }

    // ---- filters and tests ----

    Result filter(const std::string& name, const Value& v, Args& args, Kwargs& kwargs, std::size_t line) {
        auto arg = [&](std::size_t k, std::string_view key) -> const Value* {
            if (k < args.size()) {
                return &args[k];
            }
            for (auto& [n, value] : kwargs) {
                if (n == key) {
                    return &value;
                }
            }
            return nullptr;
        };
        if (name == "tojson") {
            const Value* indent = arg(0, "indent");
            for (auto& [n, value] : kwargs) {
                if (n != "indent" && n != "ensure_ascii" && n != "sort_keys" && n != "separators") {
                    return fail(line, "tojson() got an unexpected argument " + n);
                }
                if ((n == "ensure_ascii" || n == "sort_keys") && value.truthy()) {
                    return fail(line, "tojson(" + n + "=true) is not supported");
                }
                if (n == "separators" && !value.is(T::none)) {
                    return fail(line, "tojson(separators=...) is not supported");
                }
            }
            if (indent != nullptr && !indent->is(T::none) && !indent->is(T::integer)) {
                return fail(line, "tojson(indent=...) takes an integer");
            }
            auto json = to_json(
                v, indent != nullptr && indent->is(T::integer) ? static_cast<int>(indent->as_int()) : -1);
            if (!json) {
                return fail(line, json.error().message);
            }
            return Value::string(std::move(*json));
        }
        if (name == "length" || name == "count") {
            switch (v.type()) {
                case T::undefined:
                    return Value::integer(0);
                case T::string:
                    return Value::integer(
                        static_cast<std::int64_t>(code_points(v.as_string().text).size() - 1));
                case T::list:
                    return Value::integer(static_cast<std::int64_t>(v.as_list().size()));
                case T::dict:
                    return Value::integer(static_cast<std::int64_t>(v.as_dict().items.size()));
                default:
                    return fail(line, std::string(type_name(v)) + " has no length");
            }
        }
        if (name == "trim") {
            if (!v.is(T::string)) {
                return fail(line, "trim needs a string");
            }
            const Value* chars = arg(0, "chars");
            return Value::string(
                strip(v.as_string(), chars != nullptr && chars->is(T::string) ? &chars->as_string() : nullptr,
                      true, true));
        }
        if (name == "string") {
            return Value::string(to_string(v));
        }
        if (name == "upper" || name == "lower" || name == "title" || name == "capitalize" ||
            name == "replace") {
            auto method = string_method(Value::string(to_string(v)), name, line);
            if (!method) {
                return method;
            }
            return method->as_function()(args, kwargs);
        }
        if (name == "first" || name == "last") {
            auto items = iterate(v, line);
            if (!items) {
                return std::unexpected(items.error());
            }
            if (items->empty()) {
                return Value();
            }
            return name == "first" ? items->front() : items->back();
        }
        if (name == "reverse") {
            if (v.is(T::string)) {
                return slice_reverse_string(v.as_string());
            }
            auto items = iterate(v, line);
            if (!items) {
                return std::unexpected(items.error());
            }
            std::ranges::reverse(*items);
            return Value::list(std::move(*items), v.origin());
        }
        if (name == "list") {
            auto items = iterate(v, line);
            if (!items) {
                return std::unexpected(items.error());
            }
            return Value::list(std::move(*items), v.origin());
        }
        if (name == "join") {
            auto items = iterate(v, line);
            if (!items) {
                return std::unexpected(items.error());
            }
            const Value* sep = arg(0, "d");
            const Value* attr = arg(1, "attribute");
            MarkedString out;
            for (std::size_t k = 0; k < items->size(); ++k) {
                if (k > 0 && sep != nullptr) {
                    out.append(to_string(*sep));
                }
                Value x = (*items)[k];
                if (attr != nullptr && attr->is(T::string)) {
                    auto a = attribute(x, attr->as_string().text, line);
                    if (!a) {
                        return a;
                    }
                    x = std::move(*a);
                }
                out.append(to_string(x));
            }
            return Value::string(std::move(out));
        }
        if (name == "default" || name == "d") {
            const Value* fallback = arg(0, "default_value");
            const Value* boolean = arg(1, "boolean");
            const bool use_fallback =
                v.is(T::undefined) || (boolean != nullptr && boolean->truthy() && !v.truthy());
            if (use_fallback) {
                return fallback != nullptr ? *fallback : Value::string("");
            }
            return v;
        }
        if (name == "int" || name == "float") {
            const Value* fallback = arg(0, "default");
            if (v.is_number() || v.is(T::boolean)) {
                const double d = v.is(T::boolean) ? (v.as_bool() ? 1 : 0) : v.as_number();
                return name == "int" ? Value::integer(static_cast<std::int64_t>(d)) : Value::real(d);
            }
            if (v.is(T::string)) {
                const std::string& t = v.as_string().text;
                char* end = nullptr;
                const double d = std::strtod(t.c_str(), &end);
                if (end != t.c_str() && *end == '\0') {
                    return name == "int" ? Value::integer(static_cast<std::int64_t>(d)) : Value::real(d);
                }
            }
            if (fallback != nullptr) {
                return *fallback;
            }
            return name == "int" ? Value::integer(0) : Value::real(0);
        }
        if (name == "abs") {
            if (v.is(T::integer)) {
                return Value::integer(v.as_int() < 0 ? -v.as_int() : v.as_int(), v.origin());
            }
            if (v.is(T::real)) {
                return Value::real(std::fabs(v.as_number()), v.origin());
            }
            return fail(line, "abs needs a number");
        }
        if (name == "items") {
            if (!v.is(T::dict)) {
                return fail(line, "items needs a dict");
            }
            Args none;
            Kwargs no_kwargs;
            return dict_method(v, "items").as_function()(none, no_kwargs);
        }
        if (name == "safe") {
            return v;
        }
        if (name == "map" || name == "select" || name == "reject" || name == "selectattr" ||
            name == "rejectattr") {
            return sequence_filter(name, v, args, kwargs, line);
        }
        return fail(line, "the filter '" + name + "' is not supported");
    }

    static Value slice_reverse_string(const MarkedString& s) {
        const auto cps = code_points(s.text);
        MarkedString out;
        for (std::size_t k = cps.size() - 1; k > 0; --k) {
            out.append(s.bytes(cps[k - 1], cps[k]));
        }
        return Value::string(std::move(out));
    }

    // map(attribute=...), map('filter'), select/reject('test'), selectattr/rejectattr('attr'[, 'test', arg]).
    Result sequence_filter(const std::string& name, const Value& v, Args& args, Kwargs& kwargs,
                           std::size_t line) {
        auto items = iterate(v, line);
        if (!items) {
            return std::unexpected(items.error());
        }
        List out;
        if (name == "map") {
            const Value* attr = nullptr;
            for (auto& [n, value] : kwargs) {
                if (n == "attribute") {
                    attr = &value;
                }
            }
            for (const Value& x : *items) {
                if (attr != nullptr && attr->is(T::string)) {
                    auto a = attribute(x, attr->as_string().text, line);
                    if (!a) {
                        return a;
                    }
                    out.push_back(std::move(*a));
                } else if (!args.empty() && args[0].is(T::string)) {
                    Args rest(args.begin() + 1, args.end());
                    Kwargs no_kwargs;
                    auto mapped = filter(args[0].as_string().text, x, rest, no_kwargs, line);
                    if (!mapped) {
                        return mapped;
                    }
                    out.push_back(std::move(*mapped));
                } else {
                    return fail(line, "map needs attribute= or a filter name");
                }
            }
            return Value::list(std::move(out), v.origin());
        }
        const bool by_attribute = name == "selectattr" || name == "rejectattr";
        const bool keep_matches = name == "select" || name == "selectattr";
        std::size_t k = 0;
        std::string attr;
        if (by_attribute) {
            if (args.empty() || !args[0].is(T::string)) {
                return fail(line, name + " needs an attribute name");
            }
            attr = args[0].as_string().text;
            k = 1;
        }
        std::string test_name;
        if (k < args.size()) {
            if (!args[k].is(T::string)) {
                return fail(line, name + " needs a test name");
            }
            test_name = args[k].as_string().text;
        }
        Args test_args(args.begin() + static_cast<std::ptrdiff_t>(std::min(args.size(), k + 1)), args.end());
        for (const Value& x : *items) {
            Value subject = x;
            if (by_attribute) {
                auto a = attribute(x, attr, line);
                if (!a) {
                    return a;
                }
                subject = std::move(*a);
            }
            bool passes = subject.truthy();
            if (!test_name.empty()) {
                auto t = test(test_name, subject, test_args, line);
                if (!t) {
                    return std::unexpected(t.error());
                }
                passes = *t;
            }
            if (passes == keep_matches) {
                out.push_back(x);
            }
        }
        return Value::list(std::move(out), v.origin());
    }

    std::expected<bool, Error> test(const std::string& name, const Value& v, const Args& args,
                                    std::size_t line) {
        auto needs_arg = [&]() -> std::expected<const Value*, Error> {
            if (args.empty()) {
                return fail(line, "the test '" + name + "' needs an argument");
            }
            return &args[0];
        };
        if (name == "defined") {
            return !v.is(T::undefined);
        }
        if (name == "undefined") {
            return v.is(T::undefined);
        }
        if (name == "none") {
            return v.is(T::none);
        }
        if (name == "boolean") {
            return v.is(T::boolean);
        }
        if (name == "true") {
            return v.is(T::boolean) && v.as_bool();
        }
        if (name == "false") {
            return v.is(T::boolean) && !v.as_bool();
        }
        if (name == "string") {
            return v.is(T::string);
        }
        if (name == "number") {
            return v.is_number() || v.is(T::boolean);
        }
        if (name == "integer") {
            return v.is(T::integer);
        }
        if (name == "float") {
            return v.is(T::real);
        }
        if (name == "mapping") {
            return v.is(T::dict);
        }
        if (name == "iterable") {
            return v.is(T::list) || v.is(T::dict) || v.is(T::string) || v.is(T::undefined);
        }
        if (name == "sequence") {
            return v.is(T::list) || v.is(T::dict) || v.is(T::string);
        }
        if (name == "callable") {
            return v.is(T::function);
        }
        if (name == "odd" || name == "even") {
            if (!v.is(T::integer)) {
                return fail(line, "the test '" + name + "' needs an integer");
            }
            return (v.as_int() % 2 != 0) == (name == "odd");
        }
        if (name == "divisibleby") {
            auto d = needs_arg();
            if (!d) {
                return std::unexpected(d.error());
            }
            if (!v.is(T::integer) || !(*d)->is(T::integer) || (*d)->as_int() == 0) {
                return fail(line, "divisibleby needs nonzero integers");
            }
            return v.as_int() % (*d)->as_int() == 0;
        }
        if (name == "lower" || name == "upper") {
            if (!v.is(T::string)) {
                return false;
            }
            const std::string& t = v.as_string().text;
            return t == ascii_case(t, name == "upper");
        }
        static const std::map<std::string, std::string, std::less<>> kComparisons = {
            {"eq", "=="}, {"equalto", "=="}, {"==", "=="}, {"ne", "!="}, {"!=", "!="},
            {"lt", "<"},  {"<", "<"},        {"gt", ">"},  {">", ">"},   {"le", "<="},
            {"<=", "<="}, {"ge", ">="},      {">=", ">="}, {"in", "in"}};
        if (auto it = kComparisons.find(name); it != kComparisons.end()) {
            auto other = needs_arg();
            if (!other) {
                return std::unexpected(other.error());
            }
            return compare(it->second, v, **other, line);
        }
        if (name == "sameas") {
            auto other = needs_arg();
            if (!other) {
                return std::unexpected(other.error());
            }
            return v.type() == (*other)->type() && equal(v, **other);
        }
        return fail(line, "the test '" + name + "' is not supported");
    }

    const Template::Program& program_;
    const Inputs& inputs_;
    Limits limits_;
    std::vector<Dict> frames_;
    MarkedString out_;
    std::size_t steps_ = 0;
    std::size_t depth_ = 0;
};

}  // namespace

std::expected<Rendered, Error> Template::render(const Inputs& inputs) const {
    Renderer renderer(*program_, inputs);
    return renderer.run();
}

// ---- Inputs -------------------------------------------------------------------------------------

Inputs::Inputs() { origins_.push_back(Origin{}); }  // id 0: the template itself

OriginId Inputs::origin(int message, const std::string& role, const std::string& field) {
    origins_.push_back(Origin{.input = true, .message = message, .role = role, .field = field});
    return static_cast<OriginId>(origins_.size() - 1);
}

Value Inputs::from_json(const nlohmann::ordered_json& json, int message, const std::string& role,
                        const std::string& field) {
    const OriginId o = origin(message, role, field);
    auto child = [&](const std::string& key) { return field.empty() ? key : field + "." + key; };
    switch (json.type()) {
        case nlohmann::ordered_json::value_t::object: {
            Dict d;
            for (const auto& [k, v] : json.items()) {
                d.set(k, from_json(v, message, role, child(k)));
            }
            return Value::dict(std::move(d), o);
        }
        case nlohmann::ordered_json::value_t::array: {
            List items;
            std::size_t k = 0;
            for (const auto& v : json) {
                items.push_back(from_json(v, message, role, child(std::to_string(k++))));
            }
            return Value::list(std::move(items), o);
        }
        case nlohmann::ordered_json::value_t::string:
            return Value::string(json.get_ref<const std::string&>(), o);
        case nlohmann::ordered_json::value_t::boolean:
            return Value::boolean(json.get<bool>(), o);
        case nlohmann::ordered_json::value_t::number_integer:
            return Value::integer(json.get<std::int64_t>(), o);
        case nlohmann::ordered_json::value_t::number_unsigned: {
            // Python's ints have no limit; past 64 bits this becomes a float and prints differently.
            const auto u = json.get<std::uint64_t>();
            if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                return Value::real(static_cast<double>(u), o);
            }
            return Value::integer(static_cast<std::int64_t>(u), o);
        }
        case nlohmann::ordered_json::value_t::number_float:
            return Value::real(json.get<double>(), o);
        case nlohmann::ordered_json::value_t::null:
        case nlohmann::ordered_json::value_t::discarded:
        case nlohmann::ordered_json::value_t::binary:
            break;
    }
    return Value::none(o);
}

void Inputs::set(const std::string& name, const nlohmann::ordered_json& value) {
    if (name == "messages" && value.is_array()) {
        List messages;
        for (std::size_t i = 0; i < value.size(); ++i) {
            const auto& m = value[i];
            const std::string role = m.is_object() && m.contains("role") && m["role"].is_string()
                                         ? m["role"].get<std::string>()
                                         : std::string();
            messages.push_back(from_json(m, static_cast<int>(i), role, ""));
        }
        values_.set(name, Value::list(std::move(messages), origin(-1, "", "messages")));
        return;
    }
    values_.set(name, from_json(value, -1, "", name));
}

}  // namespace tunvord::chat
