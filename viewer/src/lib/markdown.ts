// Markdown for model replies, parsed into a small tree whose text nodes keep their place in the
// source: each visible run is a [from, to) range of the reply. The renderer can then split runs at
// token boundaries, so every token stays its own clickable span inside headings, lists and code.
//
// Safe by construction: there is no HTML node at all. Raw HTML in a reply is text. Links keep only
// http, https and mailto targets; anything else renders as its label.
//
// Covered: paragraphs (single line breaks kept, as replies use them), ATX headings, bullet and
// numbered lists with nesting by indent, fenced code (an unclosed fence runs to the end, so a
// streaming block renders as code), block quotes, rules, pipe tables, **strong**, *em*, ~~del~~,
// `code`, [links](url), bare URLs and backslash escapes. An unclosed delimiter stays as text.

export type Inline =
  | { t: "text"; from: number; to: number }
  | { t: "code"; from: number; to: number }
  | { t: "strong" | "em" | "del"; children: Inline[] }
  | { t: "link"; href: string; children: Inline[] }
  | { t: "br" };

export type Block =
  | { t: "p"; children: Inline[] }
  | { t: "h"; level: number; children: Inline[] }
  | { t: "list"; ordered: boolean; start: number; items: Block[][] }
  | { t: "code"; lang: string; from: number; to: number }
  | { t: "quote"; children: Block[] }
  | { t: "table"; align: ("left" | "center" | "right" | null)[]; head: Inline[][]; rows: Inline[][][] }
  | { t: "hr" };

interface Line {
  from: number; // offset of the line's first character
  text: string; // without its newline
}

type Range = [number, number];

function lines(src: string, from = 0, to = src.length): Line[] {
  const out: Line[] = [];
  let at = from;
  while (at <= to) {
    let end = src.indexOf("\n", at);
    if (end < 0 || end > to) end = to;
    out.push({ from: at, text: src.slice(at, end) });
    if (end >= to) break;
    at = end + 1;
  }
  return out;
}

const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([\w+-]*)/;
const HEADING = /^ {0,3}(#{1,6})(?:[ \t]+|$)/;
const RULE = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
const QUOTE = /^ {0,3}> ?/;
const ITEM = /^( *)([-*+]|\d{1,9}[.)])[ \t]+/;
const BLANK = /^\s*$/;
const TABLE_RULE = /^ *\|? *:?-{1,}:? *(\| *:?-{1,}:? *)*\|? *$/;

function startsBlock(text: string): boolean {
  return FENCE.test(text) || HEADING.test(text) || RULE.test(text) || QUOTE.test(text) || ITEM.test(text);
}

export function parse(src: string): Block[] {
  return blocks(src, lines(src));
}

function blocks(src: string, ls: Line[]): Block[] {
  const out: Block[] = [];
  let i = 0;
  while (i < ls.length) {
    const line = ls[i]!;
    const text = line.text;
    if (BLANK.test(text)) {
      i++;
      continue;
    }
    let m: RegExpExecArray | null;
    if ((m = FENCE.exec(text))) {
      const fence = m[1]!;
      const closer = new RegExp(`^ {0,3}${fence[0] === "`" ? "`" : "~"}{${fence.length},}\\s*$`);
      let j = i + 1;
      while (j < ls.length && !closer.test(ls[j]!.text)) j++;
      const from = ls[i + 1]?.from ?? line.from + text.length;
      const last = j - 1 > i ? ls[j - 1]! : null;
      const to = last ? last.from + last.text.length : from;
      out.push({ t: "code", lang: m[2] ?? "", from: Math.min(from, to), to });
      i = j + 1;
      continue;
    }
    if ((m = HEADING.exec(text))) {
      let end = text.length;
      const trail = /[ \t]+#+[ \t]*$/.exec(text);
      if (trail) end = trail.index;
      out.push({ t: "h", level: m[1]!.length, children: inlines(src, [[line.from + m[0].length, line.from + Math.max(m[0].length, end)]]) });
      i++;
      continue;
    }
    if (RULE.test(text)) {
      out.push({ t: "hr" });
      i++;
      continue;
    }
    if (QUOTE.test(text)) {
      const inner: Line[] = [];
      while (i < ls.length && QUOTE.test(ls[i]!.text)) {
        const q = QUOTE.exec(ls[i]!.text)!;
        inner.push({ from: ls[i]!.from + q[0].length, text: ls[i]!.text.slice(q[0].length) });
        i++;
      }
      out.push({ t: "quote", children: blocks(src, inner) });
      continue;
    }
    if (ITEM.test(text)) {
      const [list, next] = listAt(src, ls, i);
      out.push(list);
      i = next;
      continue;
    }
    if (text.includes("|") && i + 1 < ls.length && TABLE_RULE.test(ls[i + 1]!.text) && ls[i + 1]!.text.includes("-")) {
      const head = cells(ls[i]!);
      const align = cells(ls[i + 1]!).map(([a, b]) => {
        const c = src.slice(a, b).trim();
        return c.startsWith(":") && c.endsWith(":") ? "center" : c.endsWith(":") ? "right" : c.startsWith(":") ? "left" : null;
      });
      const rows: Inline[][][] = [];
      let j = i + 2;
      while (j < ls.length && ls[j]!.text.includes("|") && !BLANK.test(ls[j]!.text)) {
        rows.push(cells(ls[j]!).map((r) => inlines(src, [r])));
        j++;
      }
      out.push({ t: "table", align, head: head.map((r) => inlines(src, [r])), rows });
      i = j;
      continue;
    }
    // A paragraph: lines up to a blank line or the start of another block.
    const segs: Range[] = [];
    while (i < ls.length && !BLANK.test(ls[i]!.text) && (segs.length === 0 || !startsBlock(ls[i]!.text))) {
      const l = ls[i]!;
      const lead = /^ */.exec(l.text)![0].length;
      segs.push([l.from + lead, l.from + l.text.replace(/\s+$/, "").length]);
      i++;
    }
    out.push({ t: "p", children: inlines(src, segs) });
  }
  return out;
}

function cells(line: Line): Range[] {
  const t = line.text;
  const out: Range[] = [];
  let start = 0;
  let end = t.length;
  const lead = /^ *\|?/.exec(t)![0].length;
  start = lead;
  const trail = /\|? *$/.exec(t.slice(start));
  if (trail && trail[0].length) end = t.length - trail[0].length;
  let a = start;
  for (let k = start; k <= end; k++) {
    if (k === end || (t[k] === "|" && t[k - 1] !== "\\")) {
      let s = a;
      let e = k;
      while (s < e && t[s] === " ") s++;
      while (e > s && t[e - 1] === " ") e--;
      out.push([line.from + s, line.from + e]);
      a = k + 1;
    }
  }
  return out;
}

// A list starting at line i: items of one kind at one indent; deeper-indented lines belong to the
// item above (continuations or a nested list).
function listAt(src: string, ls: Line[], i: number): [Block, number] {
  const first = ITEM.exec(ls[i]!.text)!;
  const indent = first[1]!.length;
  const ordered = /\d/.test(first[2]!);
  const start = ordered ? parseInt(first[2]!, 10) : 1;
  const items: Block[][] = [];
  while (i < ls.length) {
    const m = ITEM.exec(ls[i]!.text);
    if (!m || m[1]!.length !== indent || /\d/.test(m[2]!) !== ordered) break;
    const body: Line[] = [{ from: ls[i]!.from + m[0].length, text: ls[i]!.text.slice(m[0].length) }];
    const contentIndent = m[0].length;
    i++;
    while (i < ls.length) {
      const l = ls[i]!;
      if (BLANK.test(l.text)) {
        // A blank line ends the item unless the next line is indented under it.
        const next = ls[i + 1];
        if (next && /^ */.exec(next.text)![0].length > indent && !BLANK.test(next.text)) {
          body.push({ from: l.from, text: "" });
          i++;
          continue;
        }
        break;
      }
      const lead = /^ */.exec(l.text)![0].length;
      const im = ITEM.exec(l.text);
      if (im && im[1]!.length <= indent) break;
      if (lead <= indent && !im && startsBlock(l.text)) break;
      const cut = Math.min(lead, contentIndent);
      body.push({ from: l.from + cut, text: l.text.slice(cut) });
      i++;
    }
    items.push(blocks(src, body));
  }
  return [{ t: "list", ordered, start, items }, i];
}

const SAFE_URL = /^(https?:\/\/|mailto:)/i;
const PUNCT = /[!-/:-@[-`{-~]/;

export function inlines(src: string, segs: Range[]): Inline[] {
  const out: Inline[] = [];
  segs.forEach(([a, b], k) => {
    if (k > 0) out.push({ t: "br" });
    out.push(...span(src, a, b));
  });
  return merge(out);
}

function merge(nodes: Inline[]): Inline[] {
  const out: Inline[] = [];
  for (const n of nodes) {
    const last = out[out.length - 1];
    if (n.t === "text" && last?.t === "text" && last.to === n.from) last.to = n.to;
    else if (n.t !== "text" || n.to > n.from) out.push(n);
  }
  return out;
}

function span(src: string, a: number, b: number): Inline[] {
  const out: Inline[] = [];
  let text = a;
  const flush = (to: number) => {
    if (to > text) out.push({ t: "text", from: text, to });
  };
  let i = a;
  while (i < b) {
    const c = src[i]!;
    if (c === "\\" && i + 1 < b && PUNCT.test(src[i + 1]!)) {
      flush(i);
      out.push({ t: "text", from: i + 1, to: i + 2 });
      i += 2;
      text = i;
      continue;
    }
    if (c === "`") {
      let n = 0;
      while (src[i + n] === "`" && i + n < b) n++;
      const tick = "`".repeat(n);
      const close = src.indexOf(tick, i + n);
      if (close >= 0 && close + n <= b && src[close + n] !== "`") {
        flush(i);
        let s = i + n;
        let e = close;
        if (e - s >= 2 && src[s] === " " && src[e - 1] === " ") {
          s++;
          e--;
        }
        out.push({ t: "code", from: s, to: e });
        i = close + n;
        text = i;
        continue;
      }
      i += n;
      continue;
    }
    const two = src.slice(i, i + 2);
    if (two === "**" || two === "__" || two === "~~") {
      const close = findClose(src, two, i + 2, b);
      if (close > i + 2) {
        flush(i);
        out.push({ t: two === "~~" ? "del" : "strong", children: merge(span(src, i + 2, close)) });
        i = close + 2;
        text = i;
        continue;
      }
    }
    if ((c === "*" || c === "_") && src[i + 1] !== c && src[i + 1] !== " " && !(c === "_" && i > a && /\w/.test(src[i - 1]!))) {
      const close = findClose(src, c, i + 1, b);
      if (close > i + 1 && src[close - 1] !== " " && !(c === "_" && /\w/.test(src[close + 1] ?? ""))) {
        flush(i);
        out.push({ t: "em", children: merge(span(src, i + 1, close)) });
        i = close + 1;
        text = i;
        continue;
      }
    }
    if (c === "[") {
      const mid = src.indexOf("](", i + 1);
      // The destination ends at its matching ")", so a target with brackets in it stays whole.
      let end = -1;
      if (mid >= 0)
        for (let k = mid + 2, depth = 0; k < b; k++) {
          if (src[k] === "(") depth++;
          else if (src[k] === ")" && depth-- === 0) {
            end = k;
            break;
          }
        }
      if (mid >= 0 && end >= 0 && end < b && !src.slice(i + 1, mid).includes("[")) {
        const href = src.slice(mid + 2, end).trim().split(/\s+/)[0] ?? "";
        flush(i);
        const label = merge(span(src, i + 1, mid));
        if (SAFE_URL.test(href)) out.push({ t: "link", href, children: label });
        else out.push(...label);
        i = end + 1;
        text = i;
        continue;
      }
    }
    if ((c === "h" || c === "H") && /^https?:\/\//i.test(src.slice(i, i + 8)) && (i === a || /[\s(]/.test(src[i - 1]!))) {
      let e = i;
      while (e < b && !/[\s<>"]/.test(src[e]!)) e++;
      while (e > i && /[.,;:!?)\]'*_]/.test(src[e - 1]!)) e--;
      flush(i);
      out.push({ t: "link", href: src.slice(i, e), children: [{ t: "text", from: i, to: e }] });
      i = e;
      text = i;
      continue;
    }
    i++;
  }
  flush(b);
  return out;
}

function findClose(src: string, d: string, from: number, b: number): number {
  let k = from;
  while (k < b) {
    const at = src.indexOf(d, k);
    if (at < 0 || at + d.length > b) return -1;
    if (src[at - 1] !== "\\" && (d.length === 2 || src[at + 1] !== d)) return at;
    k = at + d.length;
  }
  return -1;
}

// Token boundaries: the start offset of each token in the text, ascending. Returns the chunks of
// [from, to) that fall in each token, with the token's index.
export function chunks(from: number, to: number, starts: readonly number[] | null): { i: number; from: number; to: number }[] {
  if (!starts || starts.length === 0) return [{ i: -1, from, to }];
  const out: { i: number; from: number; to: number }[] = [];
  let lo = 0;
  let hi = starts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (starts[mid]! <= from) lo = mid;
    else hi = mid - 1;
  }
  let k = lo;
  let at = from;
  while (at < to) {
    const next = k + 1 < starts.length ? Math.min(to, starts[k + 1]!) : to;
    if (next > at) out.push({ i: k, from: at, to: next });
    at = Math.max(at, next);
    k++;
    if (k >= starts.length) {
      if (at < to) out.push({ i: starts.length - 1, from: at, to });
      break;
    }
  }
  return out;
}

// The start offsets of pieces of text laid end to end.
export function starts(pieces: readonly string[]): number[] {
  const out: number[] = [];
  let at = 0;
  for (const p of pieces) {
    out.push(at);
    at += p.length;
  }
  return out;
}
