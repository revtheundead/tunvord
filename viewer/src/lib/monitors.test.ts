import { describe, expect, it } from "vitest";
import { lgamma, pct, upperBound } from "./monitors";

describe("upperBound", () => {
  it("matches the Clopper-Pearson one-sided 95% bound", () => {
    expect(upperBound(12, 1000)).toBeCloseTo(0.01937, 4);
    expect(upperBound(0, 300)).toBeCloseTo(0.009936, 5);
    expect(upperBound(3, 299)).toBeCloseTo(0.025726, 5);
    expect(upperBound(5, 5)).toBe(1);
    expect(upperBound(1, 0)).toBeNull();
  });
  it("rests on a sound ln Γ", () => {
    expect(lgamma(1)).toBeCloseTo(0, 10);
    expect(lgamma(11)).toBeCloseTo(Math.log(3628800), 9);
  });
  it("formats rates", () => {
    expect(pct(0.01937)).toBe("1.9%");
    expect(pct(0.0042)).toBe("0.42%");
  });
});
