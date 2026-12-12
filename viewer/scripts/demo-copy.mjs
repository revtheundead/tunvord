// Puts the demo's recordings beside the demo build: demo/session.json (the live tabs),
// demo/chat.json and demo/playground.json (the recorded Chat and Playground) into dist-demo/.
import { copyFileSync, existsSync } from "node:fs";

// The gallery build reuses the recordings, so axe sees every tab with data in it.
const out = process.argv[2] ?? "dist-demo";

const files = [
  ["session.json", "npm run record (see scripts/record.mjs)"],
  ["chat.json", "scripts/record-chat.mjs"],
  ["playground.json", "scripts/record-playground.mjs"],
];
const missing = files.filter(([f]) => !existsSync(`demo/${f}`));
if (missing.length) {
  for (const [f, how] of missing) console.error(`demo/${f} is missing: record it with ${how}`);
  process.exit(1);
}
for (const [f] of files) copyFileSync(`demo/${f}`, `${out}/${f}`);
console.log(`${out}/ is the static demo: index.html, its assets and ${files.map(([f]) => f).join(", ")}`);
