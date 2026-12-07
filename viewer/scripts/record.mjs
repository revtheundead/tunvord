// Records a session from a running engine's viewer API, for the static demo or to share:
//   node scripts/record.mjs <viewer URL with #token=...> <seconds> <out.json> ["note"]
// It listens to /v1/viewer/events for the given time, then fetches every request's tokens. Client
// addresses become documentation addresses (192.0.2.x) and the access mode "local", so a file
// says nothing about the network it was recorded on. Every prompt is printed at the end: a
// recording that will be published must hold made-up prompts only, and a person checks them.
import { writeFileSync } from "node:fs";

const [url, seconds = "60", out = "session.json", note] = process.argv.slice(2);
if (!url) {
  console.error("usage: node scripts/record.mjs <viewer URL with #token=...> <seconds> <out.json> [note]");
  process.exit(2);
}
const origin = new URL(url).origin;
const token = /#token=([0-9a-f]+)/.exec(url)?.[1];
const headers = token ? { Authorization: `Bearer ${token}` } : {};

const addresses = new Map();
const scrub = (a) => {
  if (typeof a !== "string") return a;
  if (!addresses.has(a)) addresses.set(a, `192.0.2.${addresses.size + 1}`);
  return addresses.get(a);
};
function clean(event, data) {
  if (event === "hello") {
    data.engine.access = "local";
    data.clients = cleanClients(data.clients);
    for (const r of data.requests) r.client = scrub(r.client);
  } else if (event === "clients") data = cleanClients(data);
  else if (event === "request" && data.request) data.request.client = scrub(data.request.client);
  return data;
}
function cleanClients(c) {
  return {
    viewers: c.viewers.map((v) => ({ ...v, address: scrub(v.address) })),
    api: c.api.map((v) => ({ ...v, address: scrub(v.address) })),
  };
}

const started = Date.now();
const events = [];
const ctl = new AbortController();
setTimeout(() => ctl.abort(), Number(seconds) * 1000);
try {
  const r = await fetch(`${origin}/v1/viewer/events`, { headers, signal: ctl.signal });
  if (!r.ok) throw new Error(`the engine answered ${r.status}`);
  const decoder = new TextDecoder();
  let buffer = "";
  for await (const chunk of r.body) {
    buffer += decoder.decode(chunk, { stream: true });
    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (!["hello", "request", "system", "clients"].includes(event) || !data) continue;
      events.push({ t: Date.now() - started, event, data: clean(event, JSON.parse(data)) });
    }
  }
} catch (e) {
  if (e.name !== "AbortError") throw e;
}
if (events[0]?.event !== "hello") throw new Error("no hello event: is the URL the viewer's, with its token?");

const ids = new Set();
for (const e of events) {
  if (e.event === "hello") for (const r of e.data.requests) ids.add(r.id);
  if (e.event === "request" && e.data.request) ids.add(e.data.request.id);
}
const traces = {};
for (const id of ids) {
  const r = await fetch(`${origin}/v1/viewer/requests/${encodeURIComponent(id)}/tokens`, { headers });
  if (r.ok) traces[id] = await r.json();
}
const recording = { format: "tunvord-session", version: "1.0", recorded: started, ...(note ? { note } : {}), events, traces };
writeFileSync(out, JSON.stringify(recording));
console.log(`${events.length} events, ${Object.keys(traces).length} requests' tokens, ${(JSON.stringify(recording).length / 1024).toFixed(0)} KiB in ${out}`);
console.log("Check every prompt is made up before publishing:");
const prompts = new Map();
for (const e of events) {
  const list = e.event === "hello" ? e.data.requests : e.event === "request" && e.data.request ? [e.data.request] : [];
  for (const r of list) prompts.set(r.id, r.prompt);
}
for (const p of prompts.values()) console.log("  -", JSON.stringify(p).slice(0, 200));
