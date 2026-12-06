// Fails the build when the viewer's built files, each gzipped at level 9 as the engine embeds
// them, add up to more than 200 KB (200,000 bytes): the budget for every asset, fonts included.
//
// Usage: node checks/size.mjs [DIST_DIR]

import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { gzipSync } from "node:zlib";

const BUDGET = 200_000;
const dist = process.argv[2] ?? new URL("../dist", import.meta.url).pathname;

function files(dir) {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? files(path) : [path];
  });
}

const rows = files(dist)
  .map((path) => {
    const bytes = readFileSync(path);
    return { file: relative(dist, path), raw: bytes.length, gzip: gzipSync(bytes, { level: 9 }).length };
  })
  .sort((a, b) => b.gzip - a.gzip);
if (rows.length === 0) {
  console.error(`no files in ${dist}: build the viewer first`);
  process.exit(1);
}
for (const r of rows) console.log(`${String(r.gzip).padStart(8)}  ${String(r.raw).padStart(8)}  ${r.file}`);
const total = rows.reduce((sum, r) => sum + r.gzip, 0);
console.log(`${String(total).padStart(8)}  gzipped in all, budget ${BUDGET} (${((100 * total) / BUDGET).toFixed(1)}%)`);
if (total > BUDGET) {
  console.error(`over budget by ${total - BUDGET} bytes`);
  process.exit(1);
}
