// The static demo's recorded Chat and Playground: replies a real engine gave, saved with how they
// were made. The demo only ever shows these; it never interpolates between them or pretends to
// generate.
import type { Tree } from "./chat";
import type { Zones } from "./playground.svelte";

export interface RecordedReply {
  value: number;
  text: string;
  tokens: number;
  finish: string | null;
}

export interface RecordedOp {
  kind: "concept" | "neurons" | "transplant";
  title: string;
  what: string;
  prompt: string;
  source?: string;
  control: { label: string; unit: string; min: number; max: number; default: number; zones: Zones | null };
  unedited: { text: string; tokens: number; finish: string | null };
  replies: RecordedReply[]; // sorted by value
}

export interface PlaygroundRecording {
  recorded: string;
  model: string;
  decoding: string;
  ops: RecordedOp[];
}

export interface ChatRecording {
  recorded: string;
  model: string | null;
  tree: Tree;
}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null;
const isReply = (v: unknown): v is RecordedReply => isObject(v) && typeof v.value === "number" && Number.isFinite(v.value) && typeof v.text === "string";

export function parsePlaygroundRecording(json: unknown): PlaygroundRecording | null {
  if (!isObject(json) || json.format !== "tunvord-playground-recording" || json.version !== 1) return null;
  if (typeof json.recorded !== "string" || typeof json.model !== "string" || !Array.isArray(json.ops) || json.ops.length === 0) return null;
  const ops: RecordedOp[] = [];
  for (const o of json.ops as unknown[]) {
    if (!isObject(o) || !["concept", "neurons", "transplant"].includes(o.kind as string)) return null;
    if (typeof o.title !== "string" || typeof o.prompt !== "string" || !isObject(o.control) || !isObject(o.unedited)) return null;
    if (!Array.isArray(o.replies) || o.replies.length === 0 || !o.replies.every(isReply)) return null;
    ops.push({ ...(o as unknown as RecordedOp), replies: [...(o.replies as RecordedReply[])].sort((a, b) => a.value - b.value) });
  }
  return { recorded: json.recorded, model: json.model, decoding: typeof json.decoding === "string" ? json.decoding : "", ops };
}

// The recorded reply whose value is closest to the slider's.
export function nearest(replies: readonly RecordedReply[], value: number): RecordedReply {
  let best = replies[0]!;
  for (const r of replies) if (Math.abs(r.value - value) < Math.abs(best.value - value)) best = r;
  return best;
}

export function parseChatRecording(json: unknown): ChatRecording | null {
  if (!isObject(json) || json.format !== "tunvord-chat-recording" || json.version !== 1 || typeof json.recorded !== "string") return null;
  const tree = json.tree;
  if (!isObject(tree) || !isObject(tree.nodes) || !isObject(tree.chosen) || Object.keys(tree.nodes).length === 0) return null;
  const nodes = tree.nodes as Tree["nodes"];
  for (const n of Object.values(nodes)) if (n.role === "assistant") n.state = "done";
  return { recorded: json.recorded, model: typeof json.model === "string" ? json.model : null, tree: tree as unknown as Tree };
}

// The stop a slider move lands on. A small move (an arrow key, or a nudge) that would snap back to
// the stop it started from goes to the next stop in its direction instead, so every key press
// moves. A larger move takes the nearest stop.
export function stepTo(stops: number[], from: number, to: number, small: number): number {
  const sorted = [...stops].sort((a, b) => a - b);
  const near = sorted.reduce((best, s) => (Math.abs(s - to) < Math.abs(best - to) ? s : best), sorted[0] ?? to);
  if (near !== from || to === from || Math.abs(to - from) > small) return near;
  const next = to > from ? sorted.find((s) => s > from) : [...sorted].reverse().find((s) => s < from);
  return next ?? from;
}
