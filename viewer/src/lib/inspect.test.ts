import { describe, expect, it } from "vitest";
import { doubt, eegCells, isSpecial, probability, step, valueAt } from "./inspect";

describe("eegCells", () => {
  it("scales each layer by its own median, on a log scale", () => {
    // Layer 0 is never read; layer 1 has median 2; layer 2 has median 100.
    const update = [
      [null, 1, 100],
      [null, 2, 400],
      [null, 8, 25],
    ];
    const cells = eegCells(update, 3);
    expect(cells[0]?.[0]).toBeNull();
    expect(cells[1]?.[1]).toBeCloseTo(0.5); // at the median
    expect(cells[2]?.[1]).toBeCloseTo(1); // four times the median
    expect(cells[1]?.[2]).toBeCloseTo(1);
    expect(cells[2]?.[2]).toBeCloseTo(0); // a quarter of it
  });
});

describe("tokens", () => {
  it("knows template tokens", () => {
    expect(isSpecial("<|im_start|>")).toBe(true);
    expect(isSpecial("<think>")).toBe(true);
    expect(isSpecial(" hello")).toBe(false);
  });
  it("buckets doubt by probability", () => {
    expect(doubt(Math.log(0.95))).toBe(0);
    expect(doubt(Math.log(0.6))).toBe(1);
    expect(doubt(Math.log(0.3))).toBe(2);
    expect(doubt(Math.log(0.05))).toBe(3);
    expect(doubt(undefined)).toBe(0);
    expect(probability(Math.log(0.5))).toBe("50%");
    expect(probability(Math.log(0.05))).toBe("5.0%");
  });
  it("reads a monitor's value from its first scored position", () => {
    const m = { name: "x", layer: 1, skip: 3, values: [0.5, 0.7], threshold: 0.6, score: 0.7, cause: [4, 5] as [number, number] };
    expect(valueAt(m, 2)).toBeNull();
    expect(valueAt(m, 4)).toBe(0.7);
    expect(valueAt(m, 5)).toBeNull();
  });
  it("keeps the cursor inside the request", () => {
    expect(step(null, 1, 5)).toBe(0);
    expect(step(null, -1, 5)).toBe(4);
    expect(step(4, 1, 5)).toBe(4);
    expect(step(0, -1, 5)).toBe(0);
    expect(step(2, 1, 0)).toBeNull();
  });
});
