// Chat's conversation: a tree of messages, so editing a message or continuing from a fork adds a
// branch and the earlier reply stays reachable. Pure functions; the state lives in chat.svelte.ts.

import type { Badge, MonitorResult } from "./types";

// One piece of a reply as it streamed: the text of a delta and the probability of its token.
export interface Piece {
  text: string;
  logprob: number | null;
  top: [string, number][];
}

export interface ChatNode {
  id: string;
  parent: string | null;
  role: "user" | "assistant";
  text: string;
  created: number;
  // Assistant only.
  pieces?: Piece[];
  thinking?: string;
  thinkingOn?: boolean;
  branchAt?: number; // the piece where this reply left the one it forked from
  requestId?: string;
  state?: "waiting" | "streaming" | "done" | "stopped" | "failed";
  // Prefill progress while waiting for the first token: prompt tokens run, of how many.
  prefill?: [number, number];
  error?: string;
  finish?: string | null;
  monitors?: MonitorResult[];
  edited?: { name?: string; ops?: { op: string; segment: string }[] } | null;
  ms?: number;
}

export interface Tree {
  nodes: Record<string, ChatNode>;
  // The child shown under each parent ("" for the top level).
  chosen: Record<string, string>;
}

export const emptyTree = (): Tree => ({ nodes: {}, chosen: {} });

const key = (parent: string | null): string => parent ?? "";

export function children(tree: Tree, parent: string | null): ChatNode[] {
  return Object.values(tree.nodes)
    .filter((n) => n.parent === parent)
    .sort((a, b) => a.created - b.created || a.id.localeCompare(b.id));
}

// The conversation shown: from the top, the chosen child at each level (the newest if none is).
export function path(tree: Tree): ChatNode[] {
  const out: ChatNode[] = [];
  let parent: string | null = null;
  for (;;) {
    const kids = children(tree, parent);
    if (kids.length === 0) return out;
    const pick: ChatNode = kids.find((k) => k.id === tree.chosen[key(parent)]) ?? kids[kids.length - 1]!;
    out.push(pick);
    parent = pick.id;
  }
}

export function add(tree: Tree, node: ChatNode): void {
  tree.nodes[node.id] = node;
  tree.chosen[key(node.parent)] = node.id;
}

export function choose(tree: Tree, id: string): void {
  const n = tree.nodes[id];
  if (n) tree.chosen[key(n.parent)] = id;
}

// Where a message sits among its siblings, for the ‹ n/m › switcher.
export function siblings(tree: Tree, id: string): { index: number; count: number; previous?: string; next?: string } {
  const n = tree.nodes[id];
  if (!n) return { index: 0, count: 0 };
  const kids = children(tree, n.parent);
  const i = kids.findIndex((k) => k.id === id);
  return { index: i, count: kids.length, previous: kids[i - 1]?.id, next: kids[i + 1]?.id };
}

// The messages a request sends: the conversation up to and including `upTo`.
export function messages(tree: Tree, upTo: string): { role: string; content: string }[] {
  const out: { role: string; content: string }[] = [];
  for (let n = tree.nodes[upTo]; n; n = n.parent ? tree.nodes[n.parent] : undefined) {
    out.unshift({ role: n.role, content: n.text });
  }
  return out;
}

// A reply's pieces up to a fork, then the chosen alternative in place of the token that was there.
export function forkPieces(pieces: Piece[], at: number, alternative: [string, number]): Piece[] {
  const kept = pieces.slice(0, at);
  return [...kept, { text: alternative[0], logprob: alternative[1], top: pieces[at]?.top ?? [] }];
}

// One stream event of /v1/chat/completions, read for Chat.
export interface ChatChunk {
  id: string | null;
  content: string;
  reasoning: string;
  logprob: number | null;
  top: [string, number][];
  finish: string | null;
  tunvord: Record<string, unknown> | null;
  error: string | null;
}

export function readChunk(data: string): ChatChunk | null {
  let j: unknown;
  try {
    j = JSON.parse(data);
  } catch {
    return null;
  }
  if (typeof j !== "object" || j === null) return null;
  const o = j as Record<string, unknown>;
  const out: ChatChunk = { id: typeof o.id === "string" ? o.id : null, content: "", reasoning: "", logprob: null, top: [], finish: null, tunvord: null, error: null };
  if (typeof o.error === "object" && o.error !== null) {
    const m = (o.error as Record<string, unknown>).message;
    out.error = typeof m === "string" ? m : "the request failed";
    return out;
  }
  if (typeof o.tunvord === "object" && o.tunvord !== null) out.tunvord = o.tunvord as Record<string, unknown>;
  const choice = Array.isArray(o.choices) ? (o.choices[0] as Record<string, unknown> | undefined) : undefined;
  if (!choice) return out;
  const delta = (choice.delta ?? {}) as Record<string, unknown>;
  if (typeof delta.content === "string") out.content = delta.content;
  const r = delta.reasoning_content ?? delta.reasoning;
  if (typeof r === "string") out.reasoning = r;
  if (typeof choice.finish_reason === "string") out.finish = choice.finish_reason;
  const tokens = (choice.logprobs as { content?: unknown } | null | undefined)?.content;
  if (Array.isArray(tokens) && tokens.length > 0) {
    // A delta is usually one token. When several made it (a character split across tokens), its
    // probability is their product and it has no single set of alternatives.
    let sum = 0;
    for (const t of tokens as { logprob?: unknown }[]) sum += typeof t.logprob === "number" ? t.logprob : 0;
    out.logprob = sum;
    if (tokens.length === 1) {
      const top = (tokens[0] as { top_logprobs?: unknown }).top_logprobs;
      if (Array.isArray(top)) {
        for (const a of top as { token?: unknown; logprob?: unknown }[]) {
          if (typeof a.token === "string" && typeof a.logprob === "number") out.top.push([a.token, a.logprob]);
        }
      }
    }
  }
  return out;
}

// What the monitors did, as the requests list's badge says it.
export function badgeOf(monitors: MonitorResult[] | undefined): Badge {
  if (!monitors) return "none";
  if (monitors.some((m) => m.blocked)) return "blocked";
  if (monitors.some((m) => m.action === "escalate")) return "escalated";
  if (monitors.some((m) => m.action !== null && m.action !== undefined)) return "flagged";
  return "none";
}

export function newId(): string {
  return Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
}
