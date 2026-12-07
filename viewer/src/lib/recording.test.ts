import { describe, expect, it } from "vitest";
import { parseRecording, schedule } from "./recording";

const hello = { t: 0, event: "hello", data: {} };

describe("parseRecording", () => {
  it("accepts version 1.x and refuses the rest", () => {
    expect(typeof parseRecording({ format: "tunvord-session", version: "1.0", recorded: 0, events: [hello], traces: {} })).toBe("object");
    expect(typeof parseRecording({ format: "tunvord-session", version: "1.7", recorded: 0, events: [hello], traces: {} })).toBe("object");
    expect(parseRecording({ format: "tunvord-session", version: "2.0", recorded: 0, events: [hello], traces: {} })).toMatch(/version 2.0/);
    expect(parseRecording({ format: "other" })).toMatch(/not a tunvord/);
    expect(parseRecording({ format: "tunvord-session", version: "1.0", events: [], traces: {} })).toMatch(/hello/);
    expect(parseRecording(null)).toBe("not a recording");
  });
});

describe("schedule", () => {
  it("keeps the rhythm but cuts long waits", () => {
    const ev = [0, 500, 30000, 30100].map((t) => ({ ...hello, t })) as never[];
    expect(schedule(ev, 4000)).toEqual([0, 500, 4500, 4600]);
  });
});
