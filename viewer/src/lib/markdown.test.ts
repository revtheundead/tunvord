import { describe, expect, it } from "vitest";
import { chunks, parse, starts, type Block, type Inline } from "./markdown";

// The visible text of inline nodes, read back from the source through their ranges.
function textOf(src: string, nodes: Inline[]): string {
  return nodes
    .map((n) => (n.t === "text" || n.t === "code" ? src.slice(n.from, n.to) : n.t === "br" ? "\n" : textOf(src, n.children)))
    .join("");
}

describe("markdown", () => {
  it("keeps paragraphs, with single line breaks", () => {
    const src = "One line\nnext line\n\nSecond para";
    const b = parse(src);
    expect(b.map((x) => x.t)).toEqual(["p", "p"]);
    expect(textOf(src, (b[0] as Extract<Block, { t: "p" }>).children)).toBe("One line\nnext line");
  });
  it("parses emphasis, code and links by source range", () => {
    const src = "A **bold** and *em* with `x()` and [site](https://example.com).";
    const p = parse(src)[0] as Extract<Block, { t: "p" }>;
    expect(p.children.map((n) => n.t)).toEqual(["text", "strong", "text", "em", "text", "code", "text", "link", "text"]);
    expect(textOf(src, p.children)).toBe("A bold and em with x() and site.");
  });
  it("never makes HTML, and drops unsafe link targets", () => {
    const src = '<script>alert(1)</script> [x](javascript:alert(1)) <img src=x onerror=y>';
    const p = parse(src)[0] as Extract<Block, { t: "p" }>;
    expect(p.children.some((n) => n.t === "link")).toBe(false);
    expect(textOf(src, p.children)).toBe("<script>alert(1)</script> x <img src=x onerror=y>");
  });
  it("leaves unclosed delimiters as text, as they stream", () => {
    const src = "Some **bold";
    expect(textOf(src, (parse(src)[0] as Extract<Block, { t: "p" }>).children)).toBe("Some **bold");
  });
  it("parses headings, lists with nesting, quotes, rules and tables", () => {
    const src = "# Title\n\n- one\n- two\n  - deep\n1. first\n2. second\n\n> quoted\n\n---\n\n| a | b |\n|---|--:|\n| 1 | 2 |";
    const b = parse(src);
    expect(b.map((x) => x.t)).toEqual(["h", "list", "list", "quote", "hr", "table"]);
    const ul = b[1] as Extract<Block, { t: "list" }>;
    expect(ul.items.length).toBe(2);
    expect(ul.items[1]!.map((x) => x.t)).toEqual(["p", "list"]);
    const t = b[5] as Extract<Block, { t: "table" }>;
    expect(t.align).toEqual([null, "right"]);
    expect(textOf(src, t.rows[0]![1]!)).toBe("2");
  });
  it("renders an unclosed fence as code to the end", () => {
    const src = "Run:\n```py\nprint(1)\nx = 2";
    const b = parse(src);
    const c = b[1] as Extract<Block, { t: "code" }>;
    expect(c.t).toBe("code");
    expect(c.lang).toBe("py");
    expect(src.slice(c.from, c.to)).toBe("print(1)\nx = 2");
  });
  it("splits a run at token boundaries", () => {
    const s = starts(["He", "llo", " **", "wor", "ld", "**"]);
    expect(chunks(0, 5, s)).toEqual([
      { i: 0, from: 0, to: 2 },
      { i: 1, from: 2, to: 5 },
    ]);
    // "wor" "ld" inside the strong run, which starts at offset 8.
    expect(chunks(8, 13, s)).toEqual([
      { i: 3, from: 8, to: 11 },
      { i: 4, from: 11, to: 13 },
    ]);
    // A token straddling markup: " **" is token 2; the visible space is its first character.
    expect(chunks(5, 6, s)).toEqual([{ i: 2, from: 5, to: 6 }]);
  });
});
