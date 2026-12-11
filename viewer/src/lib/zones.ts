// The low-fluency zones as bands on a slider: the measured zone at each end, and the lighter edge
// band where the boundary lies between the last fluent and the first low-fluency strength.

export interface Zones {
  low: { from: number; fluent_to: number };
  high: { from: number; fluent_to: number };
}

export type Band = { from: number; to: number; kind: "low" | "edge" };

export function bands(z: Zones | null | undefined, min: number, max: number): Band[] {
  if (!z) return [];
  return [
    { from: min, to: z.low.from, kind: "low" as const },
    { from: z.low.from, to: z.low.fluent_to, kind: "edge" as const },
    { from: z.high.fluent_to, to: z.high.from, kind: "edge" as const },
    { from: z.high.from, to: max, kind: "low" as const },
  ].filter((b) => b.to > b.from);
}
