import { describe, expect, it } from "vitest";
import { nearest, parseChatRecording, parsePlaygroundRecording, stepTo } from "./recorded";

const reply = (value: number) => ({ value, text: `at ${value}`, tokens: 3, finish: "length" });
const op = {
  kind: "concept",
  title: "Concept · ocean",
  what: "adds the ocean direction",
  prompt: "Describe a city street.",
  control: { label: "Strength", unit: "", min: -2.5, max: 2.5, default: 0.4, zones: null },
  unedited: { text: "plain", tokens: 2, finish: "length" },
  replies: [reply(-2.5), reply(0), reply(0.4), reply(0.5), reply(2.5)],
};
const pg = { format: "tunvord-playground-recording", version: 1, recorded: "2026-12-12T01:00:00Z", model: "qwen3-1_7b-q8_0", decoding: "greedy", ops: [op] };

describe("parsePlaygroundRecording", () => {
  it("reads a recording and sorts each op's replies by value", () => {
    const r = parsePlaygroundRecording({ ...pg, ops: [{ ...op, replies: [...op.replies].reverse() }] });
    expect(r?.ops[0]?.replies.map((x) => x.value)).toEqual([-2.5, 0, 0.4, 0.5, 2.5]);
  });
  it("refuses anything else, so the tab says it needs an engine", () => {
    expect(parsePlaygroundRecording(null)).toBeNull();
    expect(parsePlaygroundRecording({ ...pg, format: "x" })).toBeNull();
    expect(parsePlaygroundRecording({ ...pg, version: 2 })).toBeNull();
    expect(parsePlaygroundRecording({ ...pg, ops: [{ ...op, replies: [] }] })).toBeNull();
    expect(parsePlaygroundRecording({ ...pg, ops: [{ ...op, replies: [{ value: "1", text: "x" }] }] })).toBeNull();
  });
});

describe("nearest", () => {
  it("picks the recorded reply closest to the slider, never one in between", () => {
    const replies = op.replies;
    expect(nearest(replies, 0.42).value).toBe(0.4);
    expect(nearest(replies, 0.46).value).toBe(0.5);
    expect(nearest(replies, 9).value).toBe(2.5);
    expect(nearest(replies, -9).value).toBe(-2.5);
  });
});

describe("parseChatRecording", () => {
  const tree = { nodes: { a: { id: "a", parent: null, role: "user", text: "hi", created: 1 } }, chosen: {} };
  it("reads a recorded tree and marks every reply finished", () => {
    const n = { id: "b", parent: "a", role: "assistant", text: "yo", created: 2, state: "streaming" };
    const r = parseChatRecording({ format: "tunvord-chat-recording", version: 1, recorded: "2026-12-12", model: "m", tree: { ...tree, nodes: { ...tree.nodes, b: n } } });
    expect(r?.tree.nodes.b?.state).toBe("done");
  });
  it("refuses anything else", () => {
    expect(parseChatRecording({ format: "tunvord-chat-recording", version: 1, recorded: "x", model: "m", tree: { nodes: {} } })).toBeNull();
    expect(parseChatRecording({ format: "other", version: 1, recorded: "x", model: "m", tree })).toBeNull();
  });
});

describe("stepTo", () => {
  const stops = [-1, -0.5, 0, 0.27, 0.5, 1];
  it("moves a small step to the next stop in its direction", () => {
    expect(stepTo(stops, 0.27, 0.28, 0.1)).toBe(0.5);
    expect(stepTo(stops, 0.27, 0.26, 0.1)).toBe(0);
    expect(stepTo(stops, 1, 1.01, 0.1)).toBe(1);
  });
  it("takes the nearest stop for a larger move", () => {
    expect(stepTo(stops, 0.27, -0.6, 0.1)).toBe(-0.5);
    expect(stepTo(stops, 0.27, 0.27, 0.1)).toBe(0.27);
  });
});
