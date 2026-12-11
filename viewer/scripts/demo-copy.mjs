// Puts the demo's recording beside the demo build: demo/session.json to dist-demo/session.json.
import { copyFileSync, existsSync } from "node:fs";

// The gallery build reuses the recording, so axe sees every tab with data in it.
const out = process.argv[2] ?? "dist-demo";

if (!existsSync("demo/session.json")) {
  console.error("demo/session.json is missing: record one with npm run record (see scripts/record.mjs)");
  process.exit(1);
}
copyFileSync("demo/session.json", `${out}/session.json`);
console.log(`${out}/ is the static demo: index.html, its assets and session.json`);
