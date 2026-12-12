// The live state of the engine, from the viewer API's event stream. One instance, shared.

import { recorded } from "./inspect";
import { type Recording, schedule } from "./recording";
import {
  type Clients,
  type EngineInfo,
  type Hello,
  type MonitorInfo,
  type RequestEvent,
  type RequestInfo,
  SCHEMA_MAJOR,
  type SystemSample,
} from "./types";

export type Connection = "connecting" | "live" | "reconnecting" | "offline" | "unauthorised" | "incompatible" | "replay";

export const KEEP_REQUESTS = 200;
const KEEP_SAMPLES = 900;
const RETRY_SECONDS = 5;

export class Live {
  connection = $state<Connection>("connecting");
  retryIn = $state(0);
  lastGap = $state<number | null>(null);
  engine = $state<EngineInfo | null>(null);
  monitors = $state<MonitorInfo[]>([]);
  requests = $state<RequestInfo[]>([]);
  system = $state<SystemSample | null>(null);
  history = $state<SystemSample[]>([]);
  clients = $state<Clients>({ viewers: [], api: [] });
  problem = $state("");
  // The viewer API version the engine speaks, from its hello: "1.5" and so on.
  schema = $state("");
  // The newest alarm that arrived while watching: a request whose badge turned from none to an
  // alarm in a live event. Requests already alarmed when the viewer connected don't count.
  alarm = $state<{ id: string; seq: number; at: number } | null>(null);
  #alarms = 0;

  // Replaying a recording: how far it has got, and whether it has ended.
  replaying = $state<{ at: number; of: number; done: boolean } | null>(null);

  #source: EventSource | null = null;
  #replay: ReturnType<typeof setTimeout>[] = [];
  #timer: ReturnType<typeof setInterval> | null = null;
  readonly base: string;

  // `base` is the engine's origin; empty when the viewer is served by the engine itself.
  constructor(base = "") {
    this.base = base;
  }

  // Trades a token from the URL fragment for a session cookie, then connects.
  async start(token: string | null): Promise<void> {
    if (token) {
      const res = await fetch(`${this.base}/v1/viewer/session`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token }),
        credentials: "same-origin",
      }).catch(() => null);
      if (!res || !res.ok) {
        this.connection = "unauthorised";
        this.problem = "This link's token isn't the engine's. It changes every time the engine starts.";
        return;
      }
    }
    this.connect();
  }

  connect(): void {
    this.#source?.close();
    this.connection = this.engine ? "reconnecting" : "connecting";
    const source = new EventSource(`${this.base}/v1/viewer/events`, { withCredentials: true });
    this.#source = source;
    source.addEventListener("hello", (e) => this.hello(JSON.parse((e as MessageEvent<string>).data) as Hello));
    source.addEventListener("request", (e) => this.request(JSON.parse((e as MessageEvent<string>).data) as RequestEvent));
    source.addEventListener("system", (e) => this.sample(JSON.parse((e as MessageEvent<string>).data) as SystemSample));
    source.addEventListener("clients", (e) => {
      this.clients = JSON.parse((e as MessageEvent<string>).data) as Clients;
    });
    source.addEventListener("gap", () => {
      this.lastGap = Date.now();
    });
    source.onerror = () => {
      if (source.readyState === EventSource.CLOSED) {
        this.offline();
      } else {
        this.connection = "reconnecting";
      }
    };
  }

  // The stream closed for good: try again on a countdown, which the pill shows.
  private offline(): void {
    this.#source?.close();
    this.connection = "offline";
    this.retryIn = RETRY_SECONDS;
    if (this.#timer) clearInterval(this.#timer);
    this.#timer = setInterval(() => {
      this.retryIn -= 1;
      if (this.retryIn <= 0 && this.#timer) {
        clearInterval(this.#timer);
        this.#timer = null;
        this.connect();
      }
    }, 1000);
  }

  hello(h: Hello): void {
    const major = Number(h.schema.split(".")[0]);
    if (major !== SCHEMA_MAJOR) {
      this.#source?.close();
      this.connection = "incompatible";
      this.problem = `This viewer reads API version ${SCHEMA_MAJOR}.x; the engine speaks ${h.schema}. Use the viewer the engine serves.`;
      return;
    }
    this.schema = h.schema;
    this.engine = h.engine;
    this.monitors = h.monitors;
    this.requests = h.requests;
    this.clients = h.clients;
    if (h.system) this.sample(h.system);
    this.connection = "live";
    this.problem = "";
  }

  request(e: RequestEvent): void {
    if (e.phase === "labelled") {
      const r = this.requests.find((x) => x.id === e.id);
      if (r) r.label = e.label;
      return;
    }
    if (e.phase === "progress") {
      const r = this.requests.find((x) => x.id === e.id);
      if (r) {
        r.completion_tokens = e.completion_tokens;
        r.reply = e.reply;
      }
      return;
    }
    const i = this.requests.findIndex((x) => x.id === e.request.id);
    const was = i >= 0 ? (this.requests[i]?.badge ?? "none") : "none";
    if (was === "none" && e.request.badge !== "none") this.alarm = { id: e.request.id, seq: ++this.#alarms, at: performance.now() };
    if (i >= 0) {
      this.requests[i] = e.request;
    } else {
      this.requests.unshift(e.request);
      if (this.requests.length > KEEP_REQUESTS) this.requests.length = KEEP_REQUESTS;
    }
  }

  sample(s: SystemSample): void {
    this.system = s;
    this.history.push(s);
    if (this.history.length > KEEP_SAMPLES) this.history.splice(0, this.history.length - KEEP_SAMPLES);
  }

  // Plays a recording in place of the engine: the same events, at their own pace with long waits
  // cut short. Each request's tokens come from the recording.
  replay(rec: Recording): void {
    this.stop();
    recorded.traces = rec.traces;
    this.engine = null;
    this.requests = [];
    this.history = [];
    this.alarm = null;
    const at = schedule(rec.events);
    this.replaying = { at: 0, of: rec.events.length, done: false };
    rec.events.forEach((e, i) => {
      this.#replay.push(
        setTimeout(() => {
          if (e.event === "hello") {
            this.hello(e.data);
            this.connection = "replay";
          } else if (e.event === "request") this.request(e.data);
          else if (e.event === "system") this.sample(e.data);
          else this.clients = e.data;
          this.replaying = { at: i + 1, of: rec.events.length, done: i + 1 === rec.events.length };
        }, at[i]),
      );
    });
  }

  stop(): void {
    this.#source?.close();
    if (this.#timer) clearInterval(this.#timer);
    for (const t of this.#replay) clearTimeout(t);
    this.#replay = [];
  }
}

// Alarms the user has opened, kept in this browser.
// Whether an alarm on this request arrived in the last few seconds: what the tier 1 glow plays for.
export function freshAlarm(alarm: { id: string; at: number } | null, id: string | undefined): boolean {
  return !!alarm && alarm.id === id && performance.now() - alarm.at < 4000;
}

export class Opened {
  ids = $state<string[]>([]);
  constructor() {
    try {
      this.ids = JSON.parse(localStorage.getItem("tunvord.opened") ?? "[]") as string[];
    } catch {
      this.ids = [];
    }
  }
  has(id: string): boolean {
    return this.ids.includes(id);
  }
  add(id: string): void {
    if (this.has(id)) return;
    this.ids = [id, ...this.ids].slice(0, 500);
    localStorage.setItem("tunvord.opened", JSON.stringify(this.ids));
  }
}
