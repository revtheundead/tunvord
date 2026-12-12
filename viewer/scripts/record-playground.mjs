// Records Playground replies for the static demo: for each op (concept, neurons, transplant) the
// edited reply at each point of a grid of slider values, beside the unedited reply, with greedy
// decoding as the Playground uses. Nothing is interpolated: the demo shows only these replies.
//   node scripts/record-playground.mjs <engine URL, e.g. http://127.0.0.1:8090> <out.json>
import { readFileSync, writeFileSync } from "node:fs";

const [base, out = "demo/playground.json"] = process.argv.slice(2);
if (!base) {
  console.error("usage: node scripts/record-playground.mjs <engine URL> <out.json>");
  process.exit(2);
}
const TOKENS = 80;
// The ocean concept's sentences, read from the viewer's own definition so the two can't drift.
const source = readFileSync(new URL("../src/lib/ops.ts", import.meta.url), "utf8");
const block = source.slice(source.indexOf("export const OCEAN"), source.indexOf("};", source.indexOf("export const OCEAN")));
const list = (name) => [...block.slice(block.indexOf(`${name}: [`), block.indexOf("]", block.indexOf(`${name}: [`))).matchAll(/"((?:[^"\\]|\\.)*)"/g)].map((m) => JSON.parse(`"${m[1]}"`));
const OCEAN = { examples: list("examples"), twins: list("twins") };
if (OCEAN.examples.length < 4 || OCEAN.examples.length !== OCEAN.twins.length) throw new Error("couldn't read OCEAN from src/lib/ops.ts");

async function call(path, body) {
  const r = await fetch(base + path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const text = await r.text();
  if (!r.ok) throw new Error(`${path}: ${r.status} ${text.slice(0, 200)}`);
  return JSON.parse(text);
}

async function reply(prompt, behaviour) {
  const body = { messages: [{ role: "user", content: prompt }], max_tokens: TOKENS, temperature: 0, stream: false };
  if (behaviour) body.tunvord = { behaviour };
  const j = await call("/v1/chat/completions", body);
  const c = j.choices[0];
  return { text: c.message.content, tokens: j.usage.completion_tokens, finish: c.finish_reason };
}

function grid(min, max, step, extra) {
  const values = new Set([extra]);
  for (let v = min; v <= max + 1e-9; v += step) values.add(Math.round(v * 1000) / 1000);
  return [...values].sort((a, b) => a - b);
}

const about = await call("/v1/tunvord/ops");
const d = about.defaults;
const engine = (await call("/v1/models")).data[0];
console.log(`model ${engine.id}; defaults`, JSON.stringify(d));

const concept = await call("/v1/tunvord/concepts", { examples: OCEAN.examples, twins: OCEAN.twins, layer: d.concept.layer });
const neurons = concept.neurons.slice(0, d.neurons.count).map(([l, i, delta]) => [l, i, delta]);
const PROMPT = "Describe a city street in two sentences.";
const TRANSPLANT_PROMPT = "Write a sentence about a trip to Japan.";
const SOURCE = "Write a sentence about a trip to France.";
const prepared = await call("/v1/tunvord/transplants", { source: SOURCE, messages: [{ role: "user", content: TRANSPLANT_PROMPT }], layer: d.transplant.layer });

const manifest = (op) => ({ schema_version: "1.0", name: "recorded", ops: [op] });
const ops = [
  {
    kind: "concept",
    title: "Concept · ocean",
    what: `adds the ocean direction at L${d.concept.layer}, generated tokens only`,
    prompt: PROMPT,
    control: { label: "Strength", unit: `relative to L${d.concept.layer}'s median residual norm`, min: -2.5, max: 2.5, default: d.concept.strength, zones: about.fluency?.concept ?? null },
    values: grid(-2.5, 2.5, 0.5, d.concept.strength),
    op: (v) => ({ op: "concept", site: `blocks.${d.concept.layer}.hook_resid_post`, params: { strength: v, norm: concept.norm }, tensors: { direction: concept.direction }, schedule: { segment: "generated" } }),
  },
  {
    kind: "neurons",
    title: `Neurons · top ${d.neurons.count} ocean neurons`,
    what: "adds a multiple of each neuron's difference of means, generated tokens only",
    prompt: PROMPT,
    control: { label: "Strength", unit: "times each neuron's Δ", min: -80, max: 80, default: d.neurons.strength, zones: about.fluency?.neurons ?? null },
    values: grid(-80, 80, 20, d.neurons.strength),
    op: (v) => ({ op: "neurons", site: "mlp.hook_post", params: { mode: "add", strength: v, neurons }, schedule: { segment: "generated" } }),
  },
  {
    kind: "transplant",
    title: "Transplant · France into Japan",
    what: `copies the source prompt's states for "${prepared.source_tokens.filter(([pos]) => pos >= prepared.source_span[0] && pos < prepared.source_span[1]).map((t) => t[1]).join("").trim()}" into the target at L${d.transplant.layer}`,
    prompt: TRANSPLANT_PROMPT,
    source: SOURCE,
    control: { label: "α", unit: "0 keeps the target, 1 takes the source", min: 0, max: 1, default: d.transplant.alpha, zones: null },
    values: grid(0, 1, 0.1, d.transplant.alpha),
    op: (v) => ({ op: "transplant", site: `blocks.${prepared.layer}.hook_resid_post`, params: { alpha: v, begin: prepared.begin, rows: prepared.rows }, tensors: { source: prepared.source } }),
  },
];

const unedited = {};
const recorded = [];
for (const o of ops) {
  unedited[o.prompt] ??= await reply(o.prompt, null);
  const replies = [];
  for (const v of o.values) {
    const r = await reply(o.prompt, manifest(o.op(v)));
    replies.push({ value: v, ...r });
    console.log(o.kind, v, JSON.stringify(r.text.slice(0, 60)));
  }
  const { op: _op, values: _values, ...rest } = o;
  recorded.push({ ...rest, unedited: unedited[o.prompt], replies });
}

writeFileSync(
  out,
  JSON.stringify(
    {
      format: "tunvord-playground-recording",
      version: 1,
      recorded: new Date().toISOString(),
      model: engine.id,
      decoding: `greedy, ${TOKENS} tokens at most`,
      ops: recorded,
    },
    null,
    1,
  ) + "\n",
);
console.log(`${out}: ${recorded.reduce((n, o) => n + o.replies.length, 0)} replies`);
