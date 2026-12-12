// Records Chat conversations for the static demo by using Chat itself against a running engine:
// it sends a message, continues the reply from one of a low-confidence token's alternatives (a
// branch), and sends a second first message as another branch. The tree Chat keeps, tokens,
// confidences and alternatives included, is written out as it is.
//   node scripts/record-chat.mjs <viewer URL served with the engine's API> <out.json> "first" "second"
import { writeFileSync } from "node:fs";
import { chromium } from "playwright-core";

const [url, out = "demo/chat.json", first, second] = process.argv.slice(2);
if (!url || !first || !second) {
  console.error('usage: node scripts/record-chat.mjs <viewer URL> <out.json> "first message" "second message"');
  process.exit(2);
}
const browser = await chromium.launch();
const page = await (await browser.newContext({ viewport: { width: 1280, height: 900 } })).newPage();
page.on("pageerror", (e) => console.error("pageerror", e.message));
const settled = () => page.waitForFunction(() => !document.querySelector('[aria-busy="true"]'), null, { timeout: 600000, polling: 500 });

await page.goto(url.replace(/#.*$/, "") + "#/chat");
await page.evaluate(() => localStorage.removeItem("tunvord.chat"));
await page.reload();
await page.locator("#message").fill(first);
await page.getByRole("button", { name: "Send", exact: true }).click();
await page.waitForSelector('[aria-busy="true"]');
await settled();

// A branch: the least confident token in the first half of the reply, continued from its most
// likely alternative that isn't what the model chose.
const tokens = page.locator(".msg.assistant .tok");
const count = await tokens.count();
let at = -1;
for (const cls of ["d3", "d2", "d1"]) {
  for (let i = 1; i < Math.floor(count / 2); i++) {
    if ((await tokens.nth(i).getAttribute("class"))?.includes(cls)) {
      at = i;
      break;
    }
  }
  if (at >= 0) break;
}
if (at < 0) throw new Error("no token below 90% in the first half of the reply");
await tokens.nth(at).click();
const alt = page.locator("button.alt:not([disabled])").first();
console.log(`branching at token ${at}: ${await tokens.nth(at).innerText()} → ${await alt.innerText()}`);
await alt.click();
await page.waitForSelector('[aria-busy="true"]');
await settled();

// A second conversation, as a branch of the first message.
await page.locator(".msg.user").first().getByRole("button", { name: "Edit" }).click();
await page.locator(".msg.user textarea").first().fill(second);
await page.getByRole("button", { name: "Send as a branch" }).click();
await page.waitForSelector('[aria-busy="true"]');
await settled();

const stored = JSON.parse(await page.evaluate(() => localStorage.getItem("tunvord.chat")));
const model = await page.evaluate(async () => (await (await fetch("/v1/viewer/state")).json()).engine?.model ?? null).catch(() => null);
writeFileSync(out, JSON.stringify({ format: "tunvord-chat-recording", version: 1, recorded: new Date().toISOString(), model, tree: stored.tree }) + "\n");
console.log(`${out}: ${Object.keys(stored.tree.nodes).length} messages`);
await browser.close();
