import { describe, expect, it } from "vitest";
import { editsPrompt, firstDifference, manifest, OCEAN, parseChunk, wordAt, type Op } from "./ops";

const concept: Op = { kind: "concept", id: 1, on: true, concept: OCEAN, layer: 14, scope: "generated", strength: 0.27, direction: "sha256:ab", norm: 41.5 };
const neurons: Op = {
  kind: "neurons",
  id: 2,
  on: true,
  concept: OCEAN,
  count: 2,
  mode: "add",
  strength: 9.5,
  fraction: 0.3,
  scope: "all",
  neurons: [
    { layer: 3, index: 7, delta: 0.5 },
    { layer: 9, index: 1, delta: 0.25 },
  ],
};

describe("manifest", () => {
  it("lists the ops that are on and ready, in order, with tensors by reference", () => {
    const m = manifest("Calm sea", [concept, neurons], "Describe a street.") as { name: string; ops: Record<string, unknown>[] };
    expect(m.name).toBe("Calm sea");
    expect(m.ops.map((o) => o.op)).toEqual(["concept", "neurons", "neurons"]);
    expect(m.ops[0]).toEqual({
      op: "concept",
      site: "blocks.14.hook_resid_post",
      params: { strength: 0.27, norm: 41.5 },
      tensors: { direction: "sha256:ab" },
      schedule: { segment: "generated" },
    });
    // "All positions" is the prompt and the generated tokens: two ops.
    expect(m.ops.slice(1).map((o) => (o.schedule as { segment: string }).segment)).toEqual(["prompt", "generated"]);
    expect((m.ops[1]!.params as { neurons: number[][] }).neurons).toEqual([
      [3, 7, 0.5],
      [9, 1, 0.25],
    ]);
    expect((m.ops[1]!.schedule as { fraction: number }).fraction).toBe(0.3);
  });

  it("leaves out an op that is off or still being computed, and is null with none left", () => {
    expect(manifest("x", [{ ...concept, on: false }], "p")).toBeNull();
    expect(manifest("x", [{ ...concept, direction: undefined }], "p")).toBeNull();
  });

  it("sends a transplant only for the prompt it was prepared against", () => {
    const t: Op = {
      kind: "transplant",
      id: 3,
      on: true,
      source: "a trip to France",
      layer: 3,
      alpha: 1,
      prepared: { forPrompt: "a trip to Japan", layer: 3, begin: 9, rows: 1, source: "sha256:cd", source_tokens: [], target_tokens: [], source_span: [9, 10], target_span: [9, 10], links: [[9, 9]] },
    };
    expect(manifest("x", [t], "a trip to Japan")).not.toBeNull();
    expect(manifest("x", [t], "a trip to Peru")).toBeNull();
  });
});

describe("editsPrompt", () => {
  it("is true for a transplant or an op on every position", () => {
    expect(editsPrompt([concept])).toBe(false);
    expect(editsPrompt([concept, neurons])).toBe(true);
    expect(editsPrompt([{ ...neurons, on: false }])).toBe(false);
  });
});

describe("parseChunk", () => {
  it("reads text, the finish reason, the tunvord object and errors", () => {
    expect(parseChunk('{"choices":[{"delta":{"content":"Hi"},"finish_reason":null}]}')).toMatchObject({ text: "Hi", finish: null });
    expect(parseChunk('{"choices":[{"delta":{},"finish_reason":"stop"}],"tunvord":{"edited":{"name":"x"}}}')).toMatchObject({
      finish: "stop",
      tunvord: { edited: { name: "x" } },
    });
    expect(parseChunk('{"error":{"message":"busy"}}')?.error).toBe("busy");
    expect(parseChunk("not json")).toBeNull();
  });
});

describe("firstDifference", () => {
  it("finds where two replies part, or null if one continues the other", () => {
    expect(firstDifference("The street was busy", "The street was a sea")).toBe(15);
    expect(firstDifference("Same", "Same, and more")).toBeNull();
  });
  it("widens the difference to its whole word", () => {
    const edited = "The street was a sea of waves";
    expect(wordAt(edited, 15)).toEqual([15, 16]);
    expect(wordAt("The street was busier", 18)).toEqual([15, 21]);
    expect(wordAt("one, two", 3)).toEqual([0, 3]);
    expect(wordAt("one,  two", 4)).toEqual([4, 5]);
    const shorter = "The city street was a vibrant tapestry";
    const at = firstDifference("The city street was alive with the hum", shorter);
    expect(at).toBe(21);
    expect(wordAt(shorter, at ?? 0)).toEqual([20, 21]);
  });
});
