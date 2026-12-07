// The live state of the engine, from the viewer API's event stream. One instance, shared.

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

export type Connection = "connecting" | "live" | "reconnecting" | "offline" | "unauthorised" | "incompatible";

const KEEP_REQUESTS = 200;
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

  #source: EventSource | null = null;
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

  stop(): void {
    this.#source?.close();
    if (this.#timer) clearInterval(this.#timer);
  }
}

// Alarms the user has opened, kept in this browser.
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
