import { describe, expect, it } from "vitest";
import { perfRequested, quantile, summarise } from "./perf";

describe("frame-time readout", () => {
  it("takes the nearest-rank quantile", () => {
    const frames = Array.from({ length: 100 }, (_, i) => i + 1);
    expect(quantile(frames, 0.95)).toBe(95);
    expect(quantile(frames, 0.5)).toBe(50);
    expect(quantile([7], 0.95)).toBe(7);
    expect(Number.isNaN(quantile([], 0.95))).toBe(true);
  });
  it("counts frames over the bar", () => {
    expect(summarise([10, 16.7, 17, 40])).toMatchObject({ frames: 4, over: 2, worst: 40 });
  });
  it("is asked for in the query or after the hash", () => {
    expect(perfRequested({ search: "?perf=1", hash: "#/" })).toBe(true);
    expect(perfRequested({ search: "", hash: "#/requests?perf=1" })).toBe(true);
    expect(perfRequested({ search: "?perf=10", hash: "" })).toBe(false);
    expect(perfRequested({ search: "", hash: "#/" })).toBe(false);
  });
});
