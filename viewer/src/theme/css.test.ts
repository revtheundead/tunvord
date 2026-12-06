import { describe, expect, it } from "vitest";
import tokens from "./tokens.json";
import { themeCss } from "./css";

describe("themeCss", () => {
  it("writes every token of both themes as a custom property", () => {
    const css = themeCss(tokens);
    for (const theme of [tokens.dark, tokens.light])
      for (const [name, value] of Object.entries(theme)) expect(css).toContain(`--${name}: ${value};`);
  });

  it("refuses a token that only one theme has", () => {
    expect(() => themeCss({ dark: { ...tokens.dark, extra: "#000000" }, light: tokens.light })).toThrow(/extra/);
  });
});
