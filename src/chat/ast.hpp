#pragma once

// The parsed form of a template, shared by the parser and the evaluator. Private to the library.

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "tunvord/chat/template.hpp"
#include "tunvord/chat/value.hpp"

namespace tunvord::chat {

struct Expr;
using ExprPtr = std::unique_ptr<Expr>;

struct Expr {
    enum class Kind : std::uint8_t {
        literal,      // value
        name,         // name
        attribute,    // a.name
        item,         // a[b]
        slice,        // a[b:c:d], each part may be null
        call,         // a(args, kwargs)
        filter,       // a | name(args, kwargs)
        test,         // a is [not] name(args); negate
        unary,        // op a: "-", "+", "not"
        binary,       // a op b: + - * / // % ** ~
        compare,      // a op b: == != < > <= >= in "not in"
        and_,         // a and b
        or_,          // a or b
        conditional,  // a if b else c (c may be null)
        list,         // [args...]
        dict,         // {kwargs...} with keys as expressions in args (pairs)
    };
    Kind kind = Kind::literal;
    Value value;
    std::string name;  // name, attribute, filter, test, or operator
    bool negate = false;
    ExprPtr a, b, c, d;
    std::vector<ExprPtr> args;
    std::vector<std::pair<std::string, ExprPtr>> kwargs;
    std::size_t line = 0;
};

struct Stmt;
using Body = std::vector<Stmt>;

struct Stmt {
    enum class Kind : std::uint8_t { text, output, if_, for_, set, break_, continue_ };
    Kind kind = Kind::text;
    std::string text;  // text: the template's own literal text
    ExprPtr expr;      // output, set (the value), for (the iterable)
    // if: one (condition, body) per if or elif; else_body for else.
    std::vector<std::pair<ExprPtr, Body>> branches;
    Body body;                         // for
    Body else_body;                    // if, for
    std::vector<std::string> targets;  // for: loop variables; set: the variable
    std::string attribute;             // set ns.attribute
    ExprPtr filter;                    // for ... if filter
    std::size_t line = 0;
};

struct Template::Program {
    Body body;
    Limits limits;
};

}  // namespace tunvord::chat
