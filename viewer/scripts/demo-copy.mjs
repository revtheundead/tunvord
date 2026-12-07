// Puts the demo's recording beside the demo build: demo/session.json to dist-demo/session.json.
import { copyFileSync, existsSync } from "node:fs";

if (!existsSync("demo/session.json")) {
  console.error("demo/session.json is missing: record one with npm run record (see scripts/record.mjs)");
  process.exit(1);
}
copyFileSync("demo/session.json", "dist-demo/session.json");
console.log("dist-demo/ is the static demo: index.html, its assets and session.json");
