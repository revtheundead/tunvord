import { describe, expect, it } from "vitest";
import { add, badgeOf, choose, emptyTree, forkPieces, messages, path, readChunk, siblings, type ChatNode } from "./chat";

const node = (id: string, parent: string | null, role: "user" | "assistant", text: string, created: number): ChatNode => ({ id, parent, role, text, created });

describe("conversation tree", () => {
  it("keeps the earlier reply reachable after an edit", () => {
    const t = emptyTree();
    add(t, node("u1", null, "user", "hello", 1));
    add(t, node("a1", "u1", "assistant", "hi", 2));
    add(t, node("u2", "a1", "user", "a poem", 3));
    add(t, node("a2", "u2", "assistant", "roses", 4));
    // Edit the second user message: a sibling branch, shown at once.
    add(t, node("u2b", "a1", "user", "a story", 5));
    add(t, node("a2b", "u2b", "assistant", "once", 6));
    expect(path(t).map((n) => n.id)).toEqual(["u1", "a1", "u2b", "a2b"]);
    expect(siblings(t, "u2b")).toEqual({ index: 1, count: 2, previous: "u2", next: undefined });
    choose(t, "u2");
    expect(path(t).map((n) => n.id)).toEqual(["u1", "a1", "u2", "a2"]);
    expect(messages(t, "u2")).toEqual([
      { role: "user", content: "hello" },
      { role: "assistant", content: "hi" },
      { role: "user", content: "a poem" },
    ]);
  });

  it("forks a reply at a token", () => {
    const pieces = [
      { text: "Once", logprob: -0.1, top: [] },
      { text: " upon", logprob: -0.9, top: [[" upon", -0.9], [" there", -1.2]] as [string, number][] },
      { text: " a", logprob: -0.01, top: [] },
    ];
    const f = forkPieces(pieces, 1, [" there", -1.2]);
    expect(f.map((p) => p.text).join("")).toBe("Once there");
    expect(f[1]?.logprob).toBe(-1.2);
    expect(f[1]?.top).toHaveLength(2);
  });
});

describe("readChunk", () => {
  it("reads content, its probability and the alternatives", () => {
    const c = readChunk(
      JSON.stringify({
        id: "chatcmpl-1",
        choices: [{ delta: { content: " Low" }, logprobs: { content: [{ token: " Low", logprob: -1.4, top_logprobs: [{ token: " Tide", logprob: -0.9 }, { token: " Low", logprob: -1.4 }] }] }, finish_reason: null }],
      }),
    );
    expect(c).toMatchObject({ id: "chatcmpl-1", content: " Low", logprob: -1.4, top: [[" Tide", -0.9], [" Low", -1.4]] });
  });

  it("multiplies a delta made of several tokens and gives it no alternatives", () => {
    const c = readChunk(JSON.stringify({ choices: [{ delta: { content: "é" }, logprobs: { content: [{ logprob: -0.5, top_logprobs: [] }, { logprob: -0.25, top_logprobs: [] }] } }] }));
    expect(c?.logprob).toBe(-0.75);
    expect(c?.top).toEqual([]);
  });

  it("reads reasoning, the finish, the tunvord object and errors", () => {
    expect(readChunk(JSON.stringify({ choices: [{ delta: { reasoning_content: "hmm" } }] }))?.reasoning).toBe("hmm");
    expect(readChunk(JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }], tunvord: { monitors: [] } }))).toMatchObject({ finish: "stop", tunvord: { monitors: [] } });
    expect(readChunk(JSON.stringify({ error: { message: "blocked" } }))?.error).toBe("blocked");
    expect(readChunk("not json")).toBeNull();
  });
});

describe("badgeOf", () => {
  const m = (action: string | null, blocked = false) => ({ name: "p", outcome: "alarm", action, score: 1, threshold: 0, calibrated: true, blocked, cause: null });
  it("says the strongest thing a monitor did", () => {
    expect(badgeOf([])).toBe("none");
    expect(badgeOf([m(null)])).toBe("none");
    expect(badgeOf([m("flag")])).toBe("flagged");
    expect(badgeOf([m("flag"), m("escalate")])).toBe("escalated");
    expect(badgeOf([m("block", true)])).toBe("blocked");
  });
});

describe("readChunk and prefill progress", () => {
  it("keeps tunvord.prefill from a chunk with no choices", () => {
    const c = readChunk(JSON.stringify({ id: "x", choices: [], tunvord: { prefill: { done: 64, of: 230 } } }));
    expect(c?.tunvord?.prefill).toEqual({ done: 64, of: 230 });
    expect(c?.content).toBe("");
  });
});
