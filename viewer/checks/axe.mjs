// axe-core over the viewer, in both themes: the component gallery (every component in every
// state) and every tab, replaying the demo recording so the tabs have data in them. Fails on any
// violation of WCAG 2.2 A and AA. Also checks that no native-looking control is left in a tab.
//
// Usage: npm run build:gallery && node checks/axe.mjs [DIST_DIR]

import { createReadStream, existsSync, readFileSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { extname, join, normalize } from "node:path";
import { chromium } from "playwright-core";

const require = createRequire(import.meta.url);
const dist = process.argv[2] ?? new URL("../dist-gallery", import.meta.url).pathname;
if (!existsSync(join(dist, "index.html"))) {
  console.error(`no build in ${dist}: run npm run build:gallery first`);
  process.exit(1);
}
const axeSource = readFileSync(require.resolve("axe-core/axe.min.js"), "utf8");
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".woff2": "font/woff2" };

const server = createServer((req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, "http://x").pathname)).replace(/^\/+/, "");
  const file = join(dist, path || "index.html");
  if (!file.startsWith(dist) || !existsSync(file) || statSync(file).isDirectory()) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, { "Content-Type": TYPES[extname(file)] ?? "application/octet-stream" });
  createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}/`;

// Each page, and how long the replay needs before it has something to show.
const PAGES = [
  ["gallery, dark", "#/gallery/dark", 600],
  ["gallery, light", "#/gallery/light", 600],
  ["overview", "#/overview", 9000],
  ["requests", "#/requests/chatcmpl-9a49977378dd0126ee242702", 30000],
  ["monitors", "#/monitors", 2000],
  ["chat", "#/chat", 2000],
  ["playground", "#/playground", 2000],
];
// Native controls that would look like the browser's, not the theme's: visible ones only.
const NATIVE = 'input[type=checkbox]:not(.sr), input[type=radio]:not(.sr), input[type=range], input[type=number], select, progress, details > summary, input[type=file]:not(.sr)';

const failures = [];
const browser = await chromium.launch();
try {
  const jobs = ["dark", "light"].flatMap((scheme) => PAGES.filter(([name]) => !name.startsWith("gallery") || name.endsWith(scheme)).map((page) => [scheme, ...page]));
  // Most of a page's time is waiting for the replay, so four are checked at once.
  const worker = async () => {
    for (let job = jobs.shift(); job; job = jobs.shift()) {
      const [scheme, name, hash, wait] = job;
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 1000 }, colorScheme: scheme, reducedMotion: "reduce" });
      const tab = await ctx.newPage();
      await tab.goto(base + hash);
      await tab.waitForTimeout(wait);
      // Folded sections hide what is in them from axe, so open every one first (a fold can hold another).
      for (let pass = 0; pass < 2; pass++) {
        await tab.evaluate(() => document.querySelectorAll('.disclosure > .head[aria-expanded="false"]').forEach((b) => b.click()));
        await tab.waitForTimeout(150);
      }
      await tab.addScriptTag({ content: axeSource });
      const result = await tab.evaluate(() =>
        // eslint-disable-next-line no-undef
        axe.run(document, { runOnly: { type: "tag", values: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"] } }),
      );
      const native = await tab.evaluate((sel) => [...document.querySelectorAll(sel)].filter((e) => e.offsetParent !== null).map((e) => e.outerHTML.slice(0, 80)), NATIVE);
      const label = `${name} (${scheme})`;
      for (const v of result.violations)
        for (const n of v.nodes) failures.push(`${label}: ${v.id}: ${n.target.join(" ")}: ${n.failureSummary?.split("\n")[1]?.trim() ?? ""}`);
      for (const n of native) failures.push(`${label}: native control: ${n}`);
      console.log(`${label}: ${result.passes.length} rules pass, ${result.violations.length} fail, ${result.incomplete.length} need review; ${native.length} native controls`);
      await ctx.close();
    }
  };
  await Promise.all(Array.from({ length: 4 }, worker));
} finally {
  await browser.close();
  server.close();
}
if (failures.length) {
  console.error(`${failures.length} problems:\n  ${failures.join("\n  ")}`);
  process.exit(1);
}
console.log("axe: no violations, no native controls");
