// The Playground's state: the op list, the prompt, the two replies (unedited and edited), and the
// calls that compute directions, prepare transplants, generate and save behaviours. Every call is
// one any API client could make (viewer/API.md); the page adds nothing private.

import { manifest, OCEAN, PROMPTS, readStream, ready, type ConceptSource, type Op } from "./ops";

export interface OpsAbout {
  base_model: string;
  layers: number;
  hidden: number;
  ffn: number;
  defaults: {
    measured_on: string;
    measured_here: boolean;
    concept: { layer: number; strength: number };
    neurons: { count: number; mode: "add"; strength: number };
    transplant: { layer: number; alpha: number };
  };
  smallest_size: { concept: string | null; neurons: string | null; transplant: string | null };
  // The low-fluency zones, for the model they were measured on; null where none were.
  fluency: null | { judge: string; concept: Zones | null; neurons: Zones | null };
}

// On each side, the judge found fewer than half the outputs fluent from `from` outward, and at
// least half at `fluent_to`, the grid point before it: the edge lies between the two.
export interface Zones {
  low: { from: number; fluent_to: number };
  high: { from: number; fluent_to: number };
}

export interface Reply {
  text: string;
  tokens: number;
  state: "empty" | "waiting" | "streaming" | "done" | "failed";
  preview: boolean;
  finish: string | null;
  edited: Record<string, unknown> | null;
  monitors: Record<string, unknown>[];
  error: string | null;
}

const empty = (): Reply => ({ text: "", tokens: 0, state: "empty", preview: false, finish: null, edited: null, monitors: [], error: null });

const PREVIEW_TOKENS = 40;
const FULL_TOKENS = 160;
const STORE = "tunvord.playground";

interface ConceptResult {
  layer: number;
  norm: number;
  direction: string;
  neurons: [number, number, number, number][];
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = (await r.json().catch(() => ({}))) as Record<string, unknown>;
  if (!r.ok) {
    const e = j.error as Record<string, unknown> | undefined;
    throw new Error(typeof e?.message === "string" ? e.message : `the engine answered ${r.status}`);
  }
  return j as T;
}

// POST /v1/tunvord/concepts?progress=1: calls `onProgress` as each sentence is read, then
// returns the concept. The server keeps built concepts per model file, so a second build is quick.
export async function buildConcept<T>(body: unknown, onProgress: (done: number, of: number) => void): Promise<T> {
  const r = await fetch("/v1/tunvord/concepts?progress=1", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok || !r.body) {
    const j = (await r.json().catch(() => ({}))) as Record<string, unknown>;
    const e = j.error as Record<string, unknown> | undefined;
    throw new Error(typeof e?.message === "string" ? e.message : `the engine answered ${r.status}`);
  }
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (value) buffer += decoder.decode(value, { stream: true });
    let end: number;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const event = /^event: (.*)$/m.exec(block)?.[1];
      const data = /^data: (.*)$/m.exec(block)?.[1];
      if (!event || data === undefined) continue;
      const j = JSON.parse(data) as Record<string, unknown>;
      if (event === "progress") onProgress(Number(j.done), Number(j.of));
      else if (event === "result") return j as T;
      else if (event === "error") throw new Error(typeof j.message === "string" ? j.message : "the concept couldn't be built");
    }
    if (done) throw new Error("the engine closed the stream before the concept was built");
  }
}

export class Playground {
  about = $state<OpsAbout | null>(null);
  name = $state("Calm sea");
  ops = $state<Op[]>([]);
  selected = $state<number | null>(null);
  prompt = $state(PROMPTS[0] ?? "");
  busy = $state<string | null>(null);
  // While a concept builds: how many of its sentences have been read.
  building = $state<{ done: number; of: number } | null>(null);
  problem = $state<string | null>(null);
  unedited = $state<Reply>(empty());
  edited = $state<Reply>(empty());
  savedSha = $state<string | null>(null);
  dirty = $state(false);

  private nextId = 1;
  private uneditedFor = "";
  private inflight: AbortController | null = null;
  // The unedited reply depends only on the prompt and length, so a change to the ops never cancels it.
  private uneditedRun: AbortController | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private concepts = new Map<string, ConceptResult>();

  async start(): Promise<void> {
    if (this.about) return;
    try {
      const r = await fetch("/v1/tunvord/ops");
      if (!r.ok) throw new Error(`the engine answered ${r.status}`);
      this.about = (await r.json()) as OpsAbout;
    } catch (e) {
      this.problem = `Couldn't read the engine's ops: ${(e as Error).message}`;
      return;
    }
    if (this.restore()) this.run(false);
    else await this.add("concept");
  }

  // A new op at the model's defaults. A concept starts from ocean.
  async add(kind: Op["kind"]): Promise<void> {
    const d = this.about?.defaults;
    if (!d) return;
    const id = this.nextId++;
    if (kind === "concept") {
      this.ops.push({ kind, id, on: true, concept: OCEAN, layer: d.concept.layer, scope: "generated", strength: d.concept.strength });
    } else if (kind === "neurons") {
      this.ops.push({ kind, id, on: true, concept: OCEAN, count: d.neurons.count, mode: "add", strength: d.neurons.strength, fraction: 1, scope: "generated", neurons: [] });
    } else {
      this.ops.push({ kind, id, on: true, source: "Write a sentence about a trip to France.", layer: d.transplant.layer, alpha: d.transplant.alpha });
      if (!PROMPTS.includes(this.prompt) || this.prompt === PROMPTS[0]) this.prompt = "Write a sentence about a trip to Japan.";
    }
    this.selected = id;
    this.changed();
    await this.prepare(this.ops[this.ops.length - 1]!);
    this.run(false);
  }

  remove(id: number): void {
    this.ops = this.ops.filter((o) => o.id !== id);
    if (this.selected === id) this.selected = this.ops[0]?.id ?? null;
    this.changed();
    this.run(false);
  }

  move(id: number, by: -1 | 1): void {
    const i = this.ops.findIndex((o) => o.id === id);
    const j = i + by;
    if (i < 0 || j < 0 || j >= this.ops.length) return;
    const list = [...this.ops];
    [list[i], list[j]] = [list[j]!, list[i]!];
    this.ops = list;
    this.changed();
    this.run(false);
  }

  op(id: number | null): Op | undefined {
    return this.ops.find((o) => o.id === id);
  }

  // Computes what an op needs from the server: a direction, a neuron ranking, a transplant's rows.
  async prepare(op: Op): Promise<void> {
    this.problem = null;
    try {
      if (op.kind === "concept" || op.kind === "neurons") {
        const layer = op.kind === "concept" ? op.layer : (this.about?.defaults.concept.layer ?? 0);
        const r = await this.concept(op.concept, layer);
        const live = this.op(op.id);
        if (live?.kind === "concept" && live.layer === layer) {
          live.direction = r.direction;
          live.norm = r.norm;
        } else if (live?.kind === "neurons") {
          live.neurons = r.neurons.slice(0, Math.max(1, Math.round(live.count))).map(([l, i, delta]) => ({ layer: l, index: i, delta }));
        }
      } else {
        this.busy = "Reading the source prompt's states…";
        const p = await post<Omit<NonNullable<typeof op.prepared>, "forPrompt">>("/v1/tunvord/transplants", {
          source: op.source,
          messages: [{ role: "user", content: this.prompt }],
          layer: op.layer,
        });
        const live = this.op(op.id);
        if (live?.kind === "transplant") live.prepared = { ...p, forPrompt: this.prompt };
      }
    } catch (e) {
      this.problem = (e as Error).message;
    } finally {
      this.busy = null;
    }
  }

  private async concept(c: ConceptSource, layer: number): Promise<ConceptResult> {
    const key = JSON.stringify([c.examples, c.twins, layer]);
    const cached = this.concepts.get(key);
    if (cached) return cached;
    const all = c.examples.length + c.twins.length;
    this.busy = `Building the ${c.name} concept: reading ${all} example sentences through the model…`;
    this.building = { done: 0, of: all };
    try {
      const r = await buildConcept<ConceptResult>({ examples: c.examples, twins: c.twins, layer }, (done, of) => {
        this.building = { done, of };
        this.busy = `Building the ${c.name} concept: ${done} of ${of} example sentences read…`;
      });
      this.concepts.set(key, r);
      return r;
    } finally {
      this.building = null;
    }
  }

  changed(): void {
    this.dirty = true;
    this.save();
  }

  // Regenerates after a change: a short preview while dragging, the full reply on release.
  schedule(preview: boolean): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = setTimeout(() => this.run(preview), preview ? 250 : 0);
  }

  run(preview: boolean): void {
    this.inflight?.abort();
    const ctl = new AbortController();
    this.inflight = ctl;
    const prompt = this.prompt;
    for (const op of this.ops) {
      if (op.on && !ready(op, prompt) && op.kind === "transplant") void this.prepare(op).then(() => this.op(op.id) && this.schedule(preview));
    }
    const behaviour = manifest(this.name, this.ops, prompt);
    const max = preview ? PREVIEW_TOKENS : FULL_TOKENS;
    if (this.uneditedFor !== `${prompt}|${max}` || this.unedited.state === "failed") {
      this.uneditedFor = `${prompt}|${max}`;
      this.uneditedRun?.abort();
      const own = new AbortController();
      this.uneditedRun = own;
      void this.generate(prompt, null, max, preview, own, (r) => (this.unedited = r));
    }
    if (behaviour) {
      void this.generate(prompt, behaviour, max, preview, ctl, (r) => (this.edited = r));
    } else {
      this.edited = { ...empty(), state: "done", error: "No op is on." };
    }
  }

  private async generate(
    prompt: string,
    behaviour: Record<string, unknown> | null,
    max: number,
    preview: boolean,
    ctl: AbortController,
    set: (r: Reply) => void,
  ): Promise<void> {
    set({ ...empty(), state: "waiting", preview });
    const body: Record<string, unknown> = {
      messages: [{ role: "user", content: prompt }],
      max_tokens: max,
      temperature: 0,
      stream: true,
    };
    if (behaviour) body.tunvord = { behaviour };
    try {
      const r = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: ctl.signal,
      });
      if (!r.ok || !r.body) {
        const j = (await r.json().catch(() => ({}))) as Record<string, Record<string, unknown>>;
        throw new Error(typeof j.error?.message === "string" ? j.error.message : `the engine answered ${r.status}`);
      }
      const out = await readStream(r.body, (text, tokens) => set({ ...empty(), state: "streaming", preview, text, tokens }));
      const t = out.tunvord ?? {};
      set({
        ...empty(),
        state: "done",
        preview,
        text: out.text,
        tokens: out.tokens,
        finish: out.finish,
        edited: (t.edited as Record<string, unknown> | undefined) ?? null,
        monitors: (t.monitors as Record<string, unknown>[] | undefined) ?? [],
      });
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      set({ ...empty(), state: "failed", preview, error: (e as Error).message });
    }
  }

  // Saves the behaviour on the engine: its sha256 names it, and Export downloads the file. The
  // Playground's own state rides in the manifest's ui field, which the engine ignores.
  async store(): Promise<string | null> {
    const m = manifest(this.name, this.ops, this.prompt);
    if (!m) {
      this.problem = "Turn on at least one op before saving.";
      return null;
    }
    m.ui = { playground: { ops: this.ops, prompt: this.prompt } };
    try {
      const r = await post<{ sha256: string }>("/v1/tunvord/behaviours", m);
      this.savedSha = r.sha256;
      this.dirty = false;
      return r.sha256;
    } catch (e) {
      this.problem = (e as Error).message;
      return null;
    }
  }

  async open(file: File): Promise<void> {
    this.problem = null;
    try {
      const r = await fetch("/v1/tunvord/behaviours", { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file });
      const j = (await r.json()) as { sha256?: string; manifest?: Record<string, unknown>; warnings?: string[]; error?: { message: string } };
      if (!r.ok || !j.manifest) throw new Error(j.error?.message ?? `the engine answered ${r.status}`);
      const ui = (j.manifest.ui as Record<string, Record<string, unknown>> | undefined)?.playground;
      if (!ui || !Array.isArray(ui.ops)) throw new Error("this behaviour wasn't saved by the Playground, so it can't be edited here; send it by its sha256 from any client");
      this.ops = ui.ops as Op[];
      this.nextId = Math.max(0, ...this.ops.map((o) => o.id)) + 1;
      this.selected = this.ops[0]?.id ?? null;
      if (typeof ui.prompt === "string") this.prompt = ui.prompt;
      this.name = typeof j.manifest.name === "string" ? j.manifest.name : this.name;
      this.savedSha = j.sha256 ?? null;
      this.dirty = false;
      if (j.warnings?.length) this.problem = j.warnings.join(" ");
      this.run(false);
    } catch (e) {
      this.problem = (e as Error).message;
    }
  }

  // The op list survives a reload (tensors are references the engine keeps while it runs).
  private save(): void {
    try {
      localStorage.setItem(STORE, JSON.stringify({ name: this.name, ops: this.ops, prompt: this.prompt, base: this.about?.base_model }));
    } catch {
      // Storage full or off: the Playground still works, it just won't survive a reload.
    }
  }

  private restore(): boolean {
    try {
      const s = JSON.parse(localStorage.getItem(STORE) ?? "null") as { name: string; ops: Op[]; prompt: string; base?: string } | null;
      if (!s || !Array.isArray(s.ops) || s.ops.length === 0 || s.base !== this.about?.base_model) return false;
      this.name = s.name;
      this.prompt = s.prompt;
      // References may be gone (the engine restarted): recompute them.
      this.ops = s.ops.map((o) => (o.kind === "concept" ? { ...o, direction: undefined, norm: undefined } : o.kind === "transplant" ? { ...o, prepared: undefined } : o));
      this.nextId = Math.max(0, ...this.ops.map((o) => o.id)) + 1;
      this.selected = this.ops[0]?.id ?? null;
      for (const op of this.ops) void this.prepare(op).then(() => this.schedule(false));
      return true;
    } catch {
      return false;
    }
  }
}
