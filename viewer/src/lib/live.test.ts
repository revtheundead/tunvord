import { describe, expect, it } from "vitest";
import { Live } from "./live.svelte";
import type { Hello, RequestInfo } from "./types";

function request(id: string, extra: Partial<RequestInfo> = {}): RequestInfo {
  return {
    id,
    request_id: "r",
    path: "/v1/chat/completions",
    stream: false,
    client: "127.0.0.1",
    user_agent: "curl/8",
    prompt: "hi",
    status: "running",
    badge: "none",
    monitors: [],
    prompt_tokens: 3,
    completion_tokens: 0,
    started: 1,
    ...extra,
  };
}

const hello: Hello = {
  schema: "1.4",
  engine: {
    version: "0.3.0",
    model: "m",
    file_type: "Q8_0",
    backend: "cpu",
    isa: "avx2",
    threads: 4,
    context: 4096,
    max_streams: 4,
    layers: 28,
    started: 0,
  },
  monitors: [],
  requests: [request("old")],
  system: null,
  clients: { viewers: [], api: [] },
};

describe("Live", () => {
  it("takes hello, then keeps requests newest first and updates them in place", () => {
    const live = new Live();
    live.hello(hello);
    expect(live.connection).toBe("live");
    live.request({ phase: "started", request: request("new") });
    live.request({ phase: "progress", id: "new", completion_tokens: 4, reply: "Hel" });
    expect(live.requests.map((r) => r.id)).toEqual(["new", "old"]);
    expect(live.requests[0]?.reply).toBe("Hel");
    live.request({ phase: "read", request: request("new", { badge: "flagged" }) });
    live.request({ phase: "finished", request: request("new", { badge: "flagged", status: "stop" }) });
    expect(live.requests).toHaveLength(2);
    expect(live.requests[0]?.status).toBe("stop");
  });

  it("refuses a newer major version with a message", () => {
    const live = new Live();
    live.hello({ ...hello, schema: "2.0" });
    expect(live.connection).toBe("incompatible");
    expect(live.problem).toContain("2.0");
    expect(live.engine).toBeNull();
  });

  it("keeps a bounded history of samples", () => {
    const live = new Live();
    for (let t = 0; t < 905; t++) {
      live.sample({
        t,
        uptime_s: t,
        decode_tokens_per_s: 0,
        prefill_tokens_per_s: 0,
        streams_active: 0,
        streams_queued: 0,
        kv_blocks_used: 0,
        kv_blocks_total: 1,
        kv_bytes_used: 0,
        requests_per_minute: 0,
      });
    }
    expect(live.history).toHaveLength(900);
    expect(live.history[0]?.t).toBe(5);
    expect(live.system?.t).toBe(904);
  });
});
