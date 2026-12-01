#include "tunvord/chat/template.hpp"

#include <gtest/gtest.h>

#include <string>

#include "tunvord/gguf/gguf.hpp"

namespace {

using tunvord::chat::Inputs;
using tunvord::chat::Limits;
using tunvord::chat::Template;

constexpr std::string_view kFixtures = TUNVORD_FIXTURES;

std::string render(std::string_view source,
                   const nlohmann::ordered_json& inputs = nlohmann::ordered_json::object(),
                   Limits limits = {}) {
    auto t = Template::parse(source, limits);
    if (!t) {
        return "parse error: " + t.error().message;
    }
    Inputs in;
    for (const auto& [k, v] : inputs.items()) {
        in.set(k, v);
    }
    auto r = t->render(in);
    return r ? r->text.text : "render error: " + r.error().message;
}

// ---- Jinja's whitespace rules, as transformers configures them -----------------------------------

TEST(Template, DashesStripWhitespaceOnTheirSide) {
    EXPECT_EQ(render("a  \n  {{- 'b' -}}  \n  c"), "abc");
    EXPECT_EQ(render("a \n{%- if true %}b{% endif %}"), "ab");
}

TEST(Template, TrimBlocksDropsTheNewlineAfterABlockTag) {
    EXPECT_EQ(render("{% if true %}\nx\n{% endif %}\ny"), "x\ny");
    EXPECT_EQ(render("{{ 'v' }}\nz"), "v\nz");  // not after an output tag
    EXPECT_EQ(render("{% if true +%}\nx{% endif %}"), "\nx");
}

TEST(Template, LstripBlocksDropsIndentationBeforeABlockTag) {
    EXPECT_EQ(render("a\n    {% if true %}b{% endif %}"), "a\nb");
    EXPECT_EQ(render("a\n  x {% if true %}b{% endif %}"), "a\n  x b");  // not at the start of a line
    EXPECT_EQ(render("a\n    {{ 'b' }}"), "a\n    b");                  // not before an output tag
    EXPECT_EQ(render("a\n    {%+ if true %}b{% endif %}"), "a\n    b");
    // After a `-%}` has already stripped the indentation (found by the template fuzzer: the
    // length went below zero). Expected values are Jinja's.
    EXPECT_EQ(render("{% if true -%}\n  {% endif %}x"), "x");
    EXPECT_EQ(render("{% if true -%}\n  y\n  {% endif %}"), "y\n");
    EXPECT_EQ(render("{% if true -%}   {% endif %}x"), "x");
}

TEST(Template, OneTrailingNewlineIsDroppedAndCommentsVanish) {
    EXPECT_EQ(render("x\n"), "x");
    EXPECT_EQ(render("x\n\n"), "x\n");
    EXPECT_EQ(render("a{# note #}b\n  {# own line #}\nc"), "ab\nc");
    EXPECT_EQ(render("line\r\nnext"), "line\nnext");
}

// ---- Expressions follow Python -------------------------------------------------------------------

TEST(Template, StringMethodsAndSlices) {
    EXPECT_EQ(render("{{ 'a</think>b'.split('</think>')[-1] }}"), "b");
    EXPECT_EQ(render("{{ '\\n\\nx\\n'.lstrip('\\n') ~ '|' ~ '  y '.strip() ~ '|' ~ 'xxyx'.rstrip('x') }}"),
              "x\n|y|xxy");
    EXPECT_EQ(render("{{ 'héllo'[::-1] }} {{ 'héllo'[1:3] }} {{ [1,2,3][::-1] }}"), "olléh él [3, 2, 1]");
    EXPECT_EQ(render("{{ 'a b  c'.split() }} {{ 'a,b,c'.split(',', 1) }} {{ 'a,b,c'.rsplit(',', 1) }}"),
              "['a', 'b', 'c'] ['a', 'b,c'] ['a,b', 'c']");
    EXPECT_EQ(render("{{ 'abc'.startswith('ab') }} {{ 'abc'.endswith(['x', 'c']) }}"), "True True");
    EXPECT_EQ(render("{{ 'a-b-a'.replace('a', 'X') }} {{ 'Hello'.upper() }} {{ 'abcabc'.find('c') }}"),
              "X-b-X HELLO 2");
}

TEST(Template, ArithmeticAndComparisons) {
    EXPECT_EQ(render("{{ 7 // 2 }} {{ -7 // 2 }} {{ -7 % 3 }} {{ 7 / 2 }} {{ 2 ** 10 }} {{ 1 + 1.5 }}"),
              "3 -4 2 3.5 1024 2.5");
    EXPECT_EQ(render("{{ 1 < 2 < 3 }} {{ 3 > 2 > 2 }} {{ 'b' in 'abc' }} {{ 4 not in [1, 2] }}"),
              "True False True True");
    EXPECT_EQ(render("{{ 1 == 1.0 }} {{ [1, 'a'] == [1, 'a'] }} {{ none }} {{ 0 or 'x' }} {{ 1 and 0 }}"),
              "True True None x 0");
    EXPECT_EQ(render("{{ 'x' if false }}|{{ 'y' if 0 else 'z' }}"), "|z");
    EXPECT_EQ(render("{{ -3 | abs }} {{ 'ab' ~ 1 }}"), "3 ab1");
}

TEST(Template, LoopsAndScopes) {
    EXPECT_EQ(render("{% for x in [1,2,3] %}{{ loop.index0 }}{{ loop.first }}{{ loop.last }} {% endfor %}"),
              "0TrueFalse 1FalseFalse 2FalseTrue ");
    EXPECT_EQ(render("{% for x in [] %}a{% else %}empty{% endfor %}"), "empty");
    EXPECT_EQ(render("{% for x in [1,2,3,4] if x is even %}{{ x }}{{ loop.length }}{% endfor %}"), "2242");
    EXPECT_EQ(render("{% for k, v in {'a': 1, 'b': 2}.items() %}{{ k }}={{ v }};{% endfor %}"), "a=1;b=2;");
    EXPECT_EQ(
        render("{% for x in [1,2,3] %}{% if x == 2 %}{% continue %}{% endif %}{% if x == 3 %}{% break %}"
               "{% endif %}{{ x }}{% endfor %}"),
        "1");
    // A set inside a loop stays inside it; a namespace carries values out.
    EXPECT_EQ(render("{% set y = 0 %}{% for x in [1,2] %}{% set y = x %}{% endfor %}{{ y }}"), "0");
    EXPECT_EQ(
        render("{% set ns = namespace(y=0) %}{% for x in [1,2] %}{% set ns.y = x %}{% endfor %}{{ ns.y }}"),
        "2");
}

TEST(Template, TestsFiltersAndUndefined) {
    EXPECT_EQ(render("{{ m.x is defined }} {{ m.content is string }} {{ flag is false }} {{ m.x }}|",
                     {{"m", {{"content", "c"}}}, {"flag", false}}),
              "False True True |");
    EXPECT_EQ(render("{{ [1,2,3] | length }} {{ 'héllo' | length }} {{ '  a ' | trim }} {{ [3,1] | first }}"),
              "3 5 a 3");
    EXPECT_EQ(render("{{ ['a','b'] | join(', ') }} {{ x | default('d') }} {{ 'v' | default('d') }}"),
              "a, b d v");
    EXPECT_EQ(render("{{ [{'n': 1}, {'n': 2}] | map(attribute='n') | list }}"), "[1, 2]");
    EXPECT_EQ(render("{{ [{'r': 'a'}, {'r': 'b'}] | selectattr('r', 'equalto', 'b') | list }}"),
              "[{'r': 'b'}]");
    EXPECT_EQ(render("{{ m.x.y }}", {{"m", nlohmann::ordered_json::object()}}),
              "render error: template line 1: cannot read 'y' of an undefined value");
}

TEST(Template, ToJsonMatchesPythonsJsonDumps) {
    EXPECT_EQ(render(R"({{ {"b": [1, 2.0, 0.1, 1e-7, 1e16, none, true], "a": "é\"\n\u0007"} | tojson }})"),
              R"({"b": [1, 2.0, 0.1, 1e-07, 1e+16, null, true], "a": "é\"\n\u0007"})");
    EXPECT_EQ(render("{{ {'a': [1, {}], 'b': []} | tojson(indent=2) }}"),
              "{\n  \"a\": [\n    1,\n    {}\n  ],\n  \"b\": []\n}");
    EXPECT_EQ(tunvord::chat::python_float(0.0001), "0.0001");
    EXPECT_EQ(tunvord::chat::python_float(0.00001), "1e-05");
    EXPECT_EQ(tunvord::chat::python_float(1234567890123456.0), "1234567890123456.0");
    EXPECT_EQ(tunvord::chat::python_float(12345678901234567.0), "1.2345678901234568e+16");
    EXPECT_EQ(tunvord::chat::python_float(-2.5), "-2.5");
}

// ---- The sandbox -----------------------------------------------------------------------------------

TEST(Template, OnlyTheListedFunctionsExist) {
    EXPECT_EQ(render("{{ open }}|{{ import }}|{{ cycler }}"), "||");
    EXPECT_EQ(render("{{ open('x') }}"), "render error: template line 1: undefined is not callable");
    EXPECT_EQ(render("{{ raise_exception('no tools') }}"),
              "render error: template line 1: the template raised an error: no tools");
    EXPECT_EQ(render("{% include 'x' %}"), "parse error: template line 1: {% include %} is not supported");
}

TEST(Template, LimitsStopRunawayTemplates) {
    Limits small;
    small.max_steps = 1000;
    EXPECT_TRUE(render("{% for x in range(100000) %}{{ x }}{% endfor %}", {}, small)
                    .starts_with("render error: template line 1: the template ran for more than 1000 steps"));
    small.max_output = 50;
    EXPECT_TRUE(render("{{ 'x' * 100 }}", {}, small).starts_with("render error"));
    std::string deep;
    for (int i = 0; i < 100; ++i) {
        deep += "{% if true %}";
    }
    EXPECT_TRUE(render(deep).starts_with("parse error"));
}

// ---- Origins ---------------------------------------------------------------------------------------

TEST(Template, EveryByteKnowsWhereItCameFrom) {
    auto t = Template::parse("<{{ m.content.split('|')[1] }}>{{ m.role }}");
    ASSERT_TRUE(t);
    Inputs in;
    in.set("messages", nlohmann::ordered_json::array({{{"role", "user"}, {"content", "a|bc"}}}));
    in.set("m", {{"role", "user"}, {"content", "a|bc"}});
    auto r = t->render(in);
    ASSERT_TRUE(r) << r.error().message;
    EXPECT_EQ(r->text.text, "<bc>user");
    EXPECT_TRUE(r->from_template(0));
    EXPECT_FALSE(r->from_template(1));
    EXPECT_TRUE(r->from_template(3));
    const auto& origin = r->origins[r->text.origin[1]];
    EXPECT_TRUE(origin.input);
    EXPECT_EQ(origin.field, "m.content");
    // Messages carry their index and role.
    auto t2 = Template::parse("{{ messages[0].content }}");
    auto r2 = t2->render(in);
    const auto& o2 = r2->origins[r2->text.origin[0]];
    EXPECT_EQ(o2.message, 0);
    EXPECT_EQ(o2.role, "user");
    EXPECT_EQ(o2.field, "content");
}

// ---- Byte for byte against transformers ------------------------------------------------------------

std::string fixture_string(const tunvord::gguf::File& f, const std::string& key) {
    // gguf-py doesn't write empty strings, so a missing key is "".
    return f.find(key) == nullptr ? std::string() : std::string(f.get_string(key).value());
}

TEST(Template, Qwen3AndQwen25RenderExactlyAsTransformersDoes) {
    auto file = tunvord::gguf::File::open(std::string(kFixtures) + "/template-cases.gguf");
    ASSERT_TRUE(file) << file.error().message;
    const auto inputs = file->get_strings("cases.input").value();
    const auto names = file->get_strings("templates").value();
    for (std::string_view name : names) {
        const std::string n(name);
        auto t = Template::parse(file->get_string("template." + n).value());
        ASSERT_TRUE(t) << n << ": " << t.error().message;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            Inputs in;
            const auto json = nlohmann::ordered_json::parse(inputs[i]);
            for (const auto& [k, v] : json.items()) {
                in.set(k, v);
            }
            const std::string key = "expected." + n + "." + std::to_string(i);
            auto r = t->render(in);
            if (!fixture_string(*file, key + ".error").empty()) {
                EXPECT_FALSE(r) << n << " case " << i << " should fail, as transformers does";
                continue;
            }
            ASSERT_TRUE(r) << n << " case " << i << ": " << r.error().message;
            EXPECT_EQ(r->text.text, fixture_string(*file, key + ".text")) << n << " case " << i;
        }
    }
}

}  // namespace
