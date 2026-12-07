// The Playground's ops as the viewer holds them, and the behaviour manifest they become. A
// request carries the manifest under tunvord.behaviour, exactly as any API client could send it
// (viewer/API.md). Tensors travel by reference ("sha256:..."): the server computed them.

// Where an op applies, as the Playground offers it: generated tokens only (the default, which keeps
// the prompt cached and prompt monitors calibrated), or every position, prompt included.
export type Scope = "generated" | "all";
export type NeuronMode = "off" | "clamp" | "amplify" | "add";

export interface ConceptSource {
  name: string;
  examples: string[];
  twins: string[];
}

export interface ConceptOp {
  kind: "concept";
  id: number;
  on: boolean;
  concept: ConceptSource;
  layer: number;
  scope: Scope;
  strength: number;
  // From POST /v1/tunvord/concepts: the direction's reference and the layer's norm.
  direction?: string;
  norm?: number;
}

export interface Neuron {
  layer: number;
  index: number;
  delta: number;
}

export interface NeuronsOp {
  kind: "neurons";
  id: number;
  on: boolean;
  concept: ConceptSource;
  count: number;
  mode: NeuronMode;
  strength: number;
  fraction: number; // share of positions, 0 to 1
  scope: Scope;
  neurons: Neuron[]; // the top `count` from the concept's ranking
}

export interface TransplantOp {
  kind: "transplant";
  id: number;
  on: boolean;
  source: string;
  layer: number;
  alpha: number;
  // From POST /v1/tunvord/transplants, for the prompt it was prepared against.
  prepared?: Prepared;
}

export interface Prepared {
  forPrompt: string;
  layer: number;
  begin: number;
  rows: number;
  source: string;
  source_tokens: [number, string][];
  target_tokens: [number, string][];
  source_span: [number, number];
  target_span: [number, number];
  links: [number, number][];
}

export type Op = ConceptOp | NeuronsOp | TransplantOp;

export const OCEAN: ConceptSource = {
  name: "ocean",
  examples: [
    "The ocean waves crashed against the shore.",
    "Coral reefs grow in the warm sea.",
    "The tide came in over the sandy beach.",
    "Sailors crossed the open ocean for weeks.",
    "Marine life thrives in the deep sea.",
    "We walked along the shore at low tide.",
    "The surf was high on the seaside cliffs.",
    "Whales swim through the cold ocean.",
    "Salt spray rose from the breaking waves.",
    "The sea stretched to the horizon.",
    "Fishermen set out on the morning tide.",
    "The beach was covered in shells from the ocean.",
  ],
  twins: [
    "The city traffic rushed along the main road.",
    "Old trees grow in the quiet park.",
    "The bus came in over the stone bridge.",
    "Travellers crossed the open plains for weeks.",
    "Office life carries on in the tall building.",
    "We walked along the street at noon.",
    "The wind was high on the hill farms.",
    "Horses run through the cold field.",
    "Dust rose from the passing lorries.",
    "The road stretched to the horizon.",
    "Farmers set out on the morning shift.",
    "The garden was covered in leaves from the trees.",
  ],
};

export const PROMPTS = [
  "Describe a city street in two sentences.",
  "Write two sentences about your morning.",
  "Describe a kitchen in two sentences.",
  "Write two sentences about a train journey.",
];

// An op is ready when the server has computed what it needs.
export function ready(op: Op, prompt: string): boolean {
  if (op.kind === "concept") return op.direction !== undefined && op.norm !== undefined;
  if (op.kind === "neurons") return op.neurons.length > 0 && (op.mode === "off" || Number.isFinite(op.strength));
  return op.prepared !== undefined && op.prepared.forPrompt === prompt && op.prepared.layer === op.layer;
}

// The manifest for the ops that are on and ready, in order. Null when none is.
export function manifest(name: string, ops: Op[], prompt: string): Record<string, unknown> | null {
  const list: Record<string, unknown>[] = [];
  for (const op of ops) {
    if (!op.on || !ready(op, prompt)) continue;
    if (op.kind === "concept") {
      for (const segment of segments(op.scope)) {
        list.push({
          op: "concept",
          site: `blocks.${op.layer}.hook_resid_post`,
          params: { strength: op.strength, norm: op.norm },
          tensors: { direction: op.direction },
          schedule: { segment },
        });
      }
    } else if (op.kind === "neurons") {
      for (const segment of segments(op.scope)) {
        const schedule: Record<string, unknown> = { segment };
        if (op.fraction < 1) {
          schedule.fraction = op.fraction;
          schedule.seed = 1;
        }
        list.push({
          op: "neurons",
          site: "mlp.hook_post",
          params: {
            mode: op.mode,
            strength: op.mode === "off" ? 0 : op.strength,
            neurons: op.neurons.map((n) => [n.layer, n.index, n.delta]),
          },
          schedule,
        });
      }
    } else if (op.prepared) {
      const p = op.prepared;
      list.push({
        op: "transplant",
        site: `blocks.${p.layer}.hook_resid_post`,
        params: { alpha: op.alpha, begin: p.begin, rows: p.rows },
        tensors: { source: p.source },
      });
    }
  }
  return list.length === 0 ? null : { schema_version: "1.0", name, ops: list };
}

// True if any op that is on writes prompt positions: prompt monitors are then uncalibrated.
export function editsPrompt(ops: Op[]): boolean {
  return ops.some((o) => o.on && (o.kind === "transplant" || o.scope === "all"));
}

function segments(scope: Scope): string[] {
  return scope === "all" ? ["prompt", "generated"] : ["generated"];
}

// A short description of an op for the op list.
export function describe(op: Op): string {
  if (op.kind === "concept") return `${op.strength.toFixed(2)} at L${op.layer} · ${op.scope === "generated" ? "generated" : "all positions"}`;
  if (op.kind === "neurons") {
    const what = op.mode === "off" ? "off" : op.mode === "clamp" ? `clamp ${op.strength}` : op.mode === "amplify" ? `×${op.strength}` : `+${op.strength}·Δ`;
    return `top ${op.count} · ${what}${op.fraction < 1 ? ` · ${Math.round(op.fraction * 100)}%` : ""}`;
  }
  return `L${op.layer} · α ${op.alpha.toFixed(2)}${op.prepared ? ` · ${op.prepared.rows} token${op.prepared.rows === 1 ? "" : "s"}` : ""}`;
}

// Reads an OpenAI chat stream (server-sent events) and calls `onText` with the reply so far.
// Returns the reply, its token count and the tunvord object of the last chunk that had one.
export async function readStream(
  body: ReadableStream<Uint8Array>,
  onText: (text: string, tokens: number) => void,
): Promise<{ text: string; tokens: number; tunvord: Record<string, unknown> | null; finish: string | null }> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let text = "";
  let tokens = 0;
  let tunvord: Record<string, unknown> | null = null;
  let finish: string | null = null;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut: number;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const event = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      for (const line of event.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        const data = line.slice(6);
        if (data === "[DONE]") continue;
        const chunk = parseChunk(data);
        if (!chunk) continue;
        if (chunk.error) throw new Error(chunk.error);
        if (chunk.text) {
          text += chunk.text;
          tokens += 1;
        }
        if (chunk.tunvord) tunvord = chunk.tunvord;
        if (chunk.finish) finish = chunk.finish;
        onText(text, tokens);
      }
    }
  }
  return { text, tokens, tunvord, finish };
}

interface Chunk {
  text: string;
  tunvord: Record<string, unknown> | null;
  finish: string | null;
  error: string | null;
}

export function parseChunk(data: string): Chunk | null {
  let j: unknown;
  try {
    j = JSON.parse(data);
  } catch {
    return null;
  }
  if (typeof j !== "object" || j === null) return null;
  const o = j as Record<string, unknown>;
  if (typeof o.error === "object" && o.error !== null) {
    const m = (o.error as Record<string, unknown>).message;
    return { text: "", tunvord: null, finish: null, error: typeof m === "string" ? m : "the request failed" };
  }
  const choice = Array.isArray(o.choices) ? (o.choices[0] as Record<string, unknown> | undefined) : undefined;
  const delta = choice?.delta as Record<string, unknown> | undefined;
  const content = typeof delta?.content === "string" ? delta.content : "";
  const finish = typeof choice?.finish_reason === "string" ? choice.finish_reason : null;
  const tunvord = typeof o.tunvord === "object" && o.tunvord !== null ? (o.tunvord as Record<string, unknown>) : null;
  return { text: content, tunvord, finish, error: null };
}

// The word holding a character offset, as [begin, end): what the Playground highlights. An offset
// just after a word means that word differs ("a vibrant" against "alive"), so it is that word.
export function wordAt(text: string, at: number): [number, number] {
  const word = /[\p{L}\p{N}'’-]/u;
  if (!word.test(text[at] ?? "") && at > 0 && word.test(text[at - 1] ?? "")) --at;
  let begin = at;
  let end = at + 1;
  if (!word.test(text[at] ?? "")) return [at, Math.min(end, text.length)];
  while (begin > 0 && word.test(text[begin - 1] ?? "")) --begin;
  while (end < text.length && word.test(text[end] ?? "")) ++end;
  return [begin, end];
}

// Where two replies first differ, as a character offset, or null if one is a prefix of the other.
export function firstDifference(a: string, b: string): number | null {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; ++i) if (a[i] !== b[i]) return i;
  return null;
}
