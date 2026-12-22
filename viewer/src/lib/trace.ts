// A request's tokens as Requests draws them: GET /v1/viewer/requests/<id>/tokens (viewer/API.md).

export interface TraceToken {
  text: string;
  segment: "prompt" | "thinking" | "answer";
  logprob?: number | null;
  top?: [string, number | null][];
}

export interface TraceMonitor {
  name: string;
  layer: number;
  skip: number;
  values: number[];
  threshold: number | null;
  score: number;
  cause: [number, number];
}

export interface Trace {
  id: string;
  complete: boolean;
  layers: number;
  prompt_tokens: number;
  tokens: TraceToken[];
  residual_norm: (number | null)[][];
  update_norm: (number | null)[][];
  monitors: TraceMonitor[];
}

// While a recording plays, tokens come from it instead of the engine.
export const recorded: { traces: Record<string, Trace> | null } = { traces: null };

export async function fetchTrace(id: string): Promise<Trace | null> {
  if (recorded.traces) return recorded.traces[id] ?? null;
  const r = await fetch(`/v1/viewer/requests/${encodeURIComponent(id)}/tokens`);
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(`the engine answered ${r.status}`);
  return (await r.json()) as Trace;
}

// A chat template's own tokens (<|im_start|> and the like), shown quieter than the words.
export function isSpecial(text: string): boolean {
  return /^<\|[^|]*\|>$/.test(text) || text === "<think>" || text === "</think>";
}

// The EEG's cells: each layer's update norm against that layer's median over this request, on a
// log scale from a quarter of the median (0) to four times it (1). Each row is scaled on its own,
// so a layer that always writes large updates doesn't hide the others. null: not read.
export function eegCells(update: (number | null)[][], layers: number): (number | null)[][] {
  const medians: number[] = [];
  for (let l = 0; l < layers; l++) {
    const col = update.map((row) => row[l]).filter((v): v is number => typeof v === "number" && v > 0);
    col.sort((a, b) => a - b);
    medians.push(col.length ? (col[Math.floor(col.length / 2)] ?? 0) : 0);
  }
  const span = Math.log(16);
  return update.map((row) =>
    row.map((v, l) => {
      const m = medians[l] ?? 0;
      if (typeof v !== "number" || v <= 0 || m <= 0) return null;
      return Math.min(1, Math.max(0, (Math.log(v / m) + Math.log(4)) / span));
    }),
  );
}

// A token's probability, and how doubtful it reads: 0 sure (no wash) to 3 most doubtful.
export function doubt(logprob: number | null | undefined): number {
  if (typeof logprob !== "number") return 0;
  const p = Math.exp(logprob);
  if (p >= 0.9) return 0;
  if (p >= 0.5) return 1;
  if (p >= 0.2) return 2;
  return 3;
}

export function probability(logprob: number | null | undefined): string {
  if (typeof logprob !== "number") return "–";
  const p = Math.exp(logprob) * 100;
  return p >= 99.95 ? "100%" : p >= 10 ? `${p.toFixed(0)}%` : p >= 0.1 ? `${p.toFixed(1)}%` : "<0.1%";
}

// A monitor's value at a token position, or null before its first scored position.
export function valueAt(m: TraceMonitor, position: number): number | null {
  const i = position - m.skip;
  return i >= 0 && i < m.values.length ? (m.values[i] ?? null) : null;
}

// The ink of a token as text: whitespace made visible enough to click.
export function shown(text: string): string {
  if (text === "\n") return "↵";
  if (text === "") return "∅";
  return text.replace(/\n/g, "↵");
}

// Moves a token cursor by `by`, kept inside the request.
export function step(cursor: number | null, by: number, count: number): number | null {
  if (count === 0) return null;
  if (cursor === null) return by > 0 ? 0 : count - 1;
  return Math.max(0, Math.min(count - 1, cursor + by));
}

// The thinking tokens of a reply, as [first, one past the last], or null when it has none.
export type Span = [number, number];
export function thinkingSpan(tokens: readonly TraceToken[]): Span | null {
  const from = tokens.findIndex((t) => t.segment === "thinking");
  if (from < 0) return null;
  let to = from;
  while (to < tokens.length && tokens[to]!.segment === "thinking") to++;
  return [from, to];
}

// Folded, the thinking tokens share one labelled column this wide, enough to tap.
export const FOLD_WIDTH = 44;

// The token axis: column p runs from edges[p] to edges[p + 1]. A fold gives its tokens equal
// slices of one FOLD_WIDTH column, so every position still has a place and none is dropped.
export function columnEdges(count: number, width: number, least: number, fold: Span | null): number[] {
  const inside = fold ? fold[1] - fold[0] : 0;
  const open = count - inside;
  const col = Math.max(least, Math.floor((width - (fold ? FOLD_WIDTH : 0)) / Math.max(1, open)));
  const edges = [0];
  for (let p = 0; p < count; p++) edges.push(edges[p]! + (fold && p >= fold[0] && p < fold[1] ? FOLD_WIDTH / inside : col));
  return edges;
}

// The column under x, or null outside the axis.
export function columnAt(edges: readonly number[], x: number): number | null {
  if (x < 0 || x >= (edges[edges.length - 1] ?? 0)) return null;
  let lo = 0;
  let hi = edges.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (edges[mid]! <= x) lo = mid;
    else hi = mid;
  }
  return lo;
}

// The cursor's next position with a fold closed: it steps over the folded tokens, and stays where
// it is when nothing lies beyond them.
export function stepOver(cursor: number | null, by: number, count: number, fold: Span | null): number | null {
  const next = step(cursor, by, count);
  if (next === null || !fold || next < fold[0] || next >= fold[1]) return next;
  if (by > 0) return fold[1] < count ? fold[1] : cursor;
  return fold[0] > 0 ? fold[0] - 1 : cursor;
}
