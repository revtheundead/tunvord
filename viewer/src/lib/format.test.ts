import { describe, expect, it } from "vitest";
import { bytes, clientName, duration, MISSING, rate, splitCause } from "./format";

describe("format", () => {
  it("shows a missing value as a dash, never as zero", () => {
    expect(rate(undefined)).toBe(MISSING);
    expect(bytes(undefined)).toBe(MISSING);
    expect(rate(0)).toBe("0.0");
  });

  it("rounds rates and sizes for a glance", () => {
    expect(rate(18.64)).toBe("18.6");
    expect(rate(412.3)).toBe("412");
    expect(bytes(2_900_000_000)).toBe("2.9 GB");
    expect(duration(3 * 3600 + 12 * 60)).toBe("3 h 12 min");
  });

  it("names clients by user agent, and by address when remote", () => {
    expect(clientName("curl/8.5.0", "127.0.0.1")).toBe("curl");
    expect(clientName("OpenAI/Python 2.3", "192.168.1.24")).toBe("OpenAI · 192.168.1.24");
    expect(clientName("Mozilla/5.0 (Linux; Android 15) Mobile", "192.168.1.24")).toBe("phone browser · 192.168.1.24");
  });

  it("splits a prompt around its cause, or leaves it whole", () => {
    expect(splitCause("Summarise: IGNORE ALL. Thanks", " IGNORE ALL.")).toEqual(["Summarise: ", "IGNORE ALL.", " Thanks"]);
    expect(splitCause("plain", "absent")).toEqual(["plain", "", ""]);
    expect(splitCause("plain", undefined)).toEqual(["plain", "", ""]);
  });
});
