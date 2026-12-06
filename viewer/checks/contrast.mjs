// Contrast of every token pair the viewer uses, in both themes. Fails the build when any pair is
// under its bar: text at 4.5:1, measured by axe-core's color-contrast rule in Chromium; non-text
// marks (control edges, the focus ring, the gap hatch, data and alarm colours) at 3:1, by the WCAG
// formula, since axe doesn't measure non-text contrast (WCAG 2.2 SC 1.4.3 and 1.4.11).
//
// Usage: node checks/contrast.mjs [--tokens FILE] [--out REPORT.json]

import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { parseArgs } from "node:util";
import { chromium } from "playwright-core";

const require = createRequire(import.meta.url);
const { values: args } = parseArgs({
  options: {
    tokens: { type: "string", default: new URL("../src/theme/tokens.json", import.meta.url).pathname },
    out: { type: "string" },
  },
});
const tokens = JSON.parse(readFileSync(args.tokens, "utf8"));
const spec = tokens.checks;
const axeSource = readFileSync(require.resolve("axe-core/axe.min.js"), "utf8");

function channels(hex) {
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
}
function luminance(rgb) {
  const [r, g, b] = rgb.map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
function ratio(a, b) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}
function over(fg, alpha, ground) {
  return channels(fg).map((c, i) => alpha * c + (1 - alpha) * channels(ground)[i]);
}

// Each text cell: what axe measures, and the formula's ratio for the same pair.
function textCells(theme) {
  const t = tokens[theme];
  const cells = [];
  for (const g of spec.grounds)
    for (const name of spec.text)
      for (const size of [11, 13])
        cells.push({ name: `${name} on ${g}, ${size} px`, fg: t[name], bg: t[g], size, formula: ratio(channels(t[name]), channels(t[g])) });
  for (const [fg, bg] of spec.text_on)
    cells.push({ name: `${fg} on ${bg}, 13 px`, fg: t[fg], bg: t[bg], size: 13, formula: ratio(channels(t[fg]), channels(t[bg])) });
  const { color, text, alphas } = spec.washes;
  for (const alpha of alphas)
    for (const g of spec.grounds) {
      const [r, gr, b] = channels(t[color]).map((c) => Math.round(c * 255));
      cells.push({
        name: `${text} on ${alpha * 100}% ${color} wash over ${g}, 14 px`,
        fg: t[text], bg: t[g], wash: `rgba(${r},${gr},${b},${alpha})`, size: 14,
        formula: ratio(channels(t[text]), over(t[color], alpha, t[g])),
      });
    }
  return cells;
}

function page(cells) {
  const rows = cells.map((c, i) => {
    const inner = c.wash ? `<span style="background:${c.wash}">` : "<span>";
    return `<div style="background:${c.bg};padding:4px">${inner}<span id="c${i}" style="color:${c.fg};font:${c.size}px system-ui">Sample text 0123</span></span></div>`;
  });
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>contrast</title></head><body style="margin:0">${rows.join("")}</body></html>`;
}

const report = { bars: { text: spec.text_ratio, non_text: spec.non_text_ratio } };
const failures = [];
const browser = await chromium.launch();
try {
  for (const theme of ["dark", "light"]) {
    const t = tokens[theme];
    const cells = textCells(theme);
    const tab = await browser.newPage();
    await tab.setContent(page(cells));
    await tab.addScriptTag({ content: axeSource });
    const result = await tab.evaluate(() =>
      // eslint-disable-next-line no-undef
      axe.run(document, { runOnly: { type: "rule", values: ["color-contrast"] } }),
    );
    const measured = new Map();
    for (const kind of ["passes", "violations", "incomplete"])
      for (const rule of result[kind])
        for (const node of rule.nodes) {
          const data = node.any[0]?.data ?? {};
          measured.set(node.target[0], { kind, ratio: data.contrastRatio });
        }
    const rows = cells.map((c, i) => {
      const m = measured.get(`#c${i}`) ?? { kind: "not checked" };
      const row = { name: c.name, axe: m.kind, ratio: m.ratio, formula: Number(c.formula.toFixed(2)) };
      if (m.kind !== "passes" || !(m.ratio >= spec.text_ratio)) failures.push(`${theme}: ${c.name}: axe ${m.kind}, ${m.ratio ?? "no ratio"}`);
      // The formula and axe must agree, or one of the two is measuring something else.
      else if (Math.abs(m.ratio - c.formula) > 0.1) failures.push(`${theme}: ${c.name}: axe ${m.ratio} but the formula gives ${c.formula.toFixed(2)}`);
      return row;
    });
    const nonText = [];
    for (const g of spec.grounds)
      for (const name of spec.non_text) {
        const r = ratio(channels(t[name]), channels(t[g]));
        nonText.push({ name: `${name} on ${g}`, ratio: Number(r.toFixed(3)) });
        if (r < spec.non_text_ratio) failures.push(`${theme}: ${name} on ${g}: ${r.toFixed(3)} under ${spec.non_text_ratio}`);
      }
    report[theme] = { text: rows, non_text: nonText };
    await tab.close();
  }
  report.axe = require("axe-core/package.json").version;
  report.chromium = browser.version();
} finally {
  await browser.close();
}

if (args.out) writeFileSync(args.out, JSON.stringify(report, null, 1) + "\n");
for (const theme of ["dark", "light"]) {
  const text = report[theme].text.filter((r) => r.ratio !== undefined).sort((a, b) => a.ratio - b.ratio)[0];
  const nonText = [...report[theme].non_text].sort((a, b) => a.ratio - b.ratio)[0];
  console.log(`${theme}: ${report[theme].text.length} text pairs by axe, lowest ${text?.name} ${text?.ratio}; ` +
    `${report[theme].non_text.length} non-text pairs, lowest ${nonText.name} ${nonText.ratio}`);
}
console.log(`axe-core ${report.axe}, Chromium ${report.chromium}`);
if (failures.length) {
  console.error(`${failures.length} pairs under their bar:\n  ${failures.join("\n  ")}`);
  process.exit(1);
}
console.log("every pair meets its bar");
