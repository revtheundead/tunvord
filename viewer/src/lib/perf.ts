// The hidden frame-time readout (?perf=1): frame times from requestAnimationFrame, summarised.
// The viewer's bar is a 95th-percentile frame time of at most 16.7 ms.

export const FRAME_BAR_MS = 16.7;

// The q-th quantile of `values` (0 to 1), by the nearest-rank method; NaN when there are none.
export function quantile(values: readonly number[], q: number): number {
  if (values.length === 0) return Number.NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.min(sorted.length, Math.max(1, Math.ceil(q * sorted.length)));
  return sorted[rank - 1]!;
}

export interface FrameSummary {
  frames: number;
  p50: number;
  p95: number;
  worst: number;
  over: number; // frames slower than the bar
}

export function summarise(frames: readonly number[]): FrameSummary {
  return {
    frames: frames.length,
    p50: quantile(frames, 0.5),
    p95: quantile(frames, 0.95),
    worst: frames.length ? Math.max(...frames) : Number.NaN,
    over: frames.filter((f) => f > FRAME_BAR_MS).length,
  };
}

// Whether the readout is asked for: ?perf=1 in the query, or in the hash's query.
export function perfRequested(location: { search: string; hash: string }): boolean {
  const query = location.search + "&" + (location.hash.split("?")[1] ?? "");
  return /(^|[?&])perf=1(&|$)/.test(query);
}
