// Chat's state: the conversation tree, the request streaming into it, and whether the Playground's
// ops apply. Every request is a plain /v1/chat/completions call any client could make
// (viewer/API.md); forks use continue_final_message.

import { add, choose, emptyTree, forkPieces, messages, newId, path, readChunk, type ChatNode, type Tree } from "./chat";
import { manifest, ready, type Op } from "./ops";
import type { MonitorResult } from "./types";

const STORE = "tunvord.chat";
const MAX_TOKENS = 1024;
const ALTERNATIVES = 5;

export interface OpsSource {
  name: string;
  ops: Op[];
}

export class Chat {
  tree = $state<Tree>(emptyTree());
  thinking = $state(false);
  useOps = $state(true);
  problem = $state<string | null>(null);
  running = $state<string | null>(null); // the reply streaming now
  // Whether the engine reports prefill progress (viewer API 1.5 and later); set from its hello.
  progress = false;
  // A recorded conversation shown in the static demo: browsable, never sent, never saved over the
  // visitor's own chat.
  recorded = $state<{ model: string | null; recorded: string } | null>(null);

  private ctl: AbortController | null = null;

  shown = $derived(path(this.tree));

  load(): void {
    try {
      const s = JSON.parse(localStorage.getItem(STORE) ?? "null") as { tree?: Tree; thinking?: boolean; useOps?: boolean } | null;
      if (s?.tree && typeof s.tree.nodes === "object") {
        // A reply cut off by a reload stays as far as it got.
        for (const n of Object.values(s.tree.nodes)) if (n.state === "waiting" || n.state === "streaming") n.state = "stopped";
        this.tree = s.tree;
      }
      if (typeof s?.thinking === "boolean") this.thinking = s.thinking;
      if (typeof s?.useOps === "boolean") this.useOps = s.useOps;
    } catch {
      // A damaged store starts a new chat.
    }
  }

  replay(rec: { model: string | null; recorded: string; tree: Tree }): void {
    this.stop();
    this.recorded = { model: rec.model, recorded: rec.recorded };
    this.tree = rec.tree;
  }

  save(): void {
    if (this.recorded) return;
    const write = (tree: Tree) => localStorage.setItem(STORE, JSON.stringify({ tree, thinking: this.thinking, useOps: this.useOps }));
    try {
      write(this.tree);
    } catch {
      // Storage full: keep the text and drop the alternatives, which are the bulk.
      try {
        const lean = JSON.parse(JSON.stringify(this.tree)) as Tree;
        for (const n of Object.values(lean.nodes)) n.pieces = n.pieces?.map((p) => ({ ...p, top: [] }));
        write(lean);
      } catch {
        // Off or still full: the chat works, it just won't survive a reload.
      }
    }
  }

  clear(): void {
    this.stop();
    this.tree = emptyTree();
    this.problem = null;
    this.save();
  }

  // The Playground's ops that apply to Chat: those on and ready. A transplant is prepared for the
  // Playground's own prompt, so it stays there.
  ops(source: OpsSource): Op[] {
    if (!this.useOps) return [];
    return source.ops.filter((o) => o.on && o.kind !== "transplant" && ready(o, ""));
  }

  // The behaviour Chat would send for this conversation, or null when no op applies.
  behaviour(source: OpsSource, prompt: string): Record<string, unknown> | null {
    return manifest(source.name, this.ops(source), prompt);
  }

  // Sends a message at the end of the conversation shown, or, with `fresh`, as the first message
  // of a new one (the earlier conversations stay under the first message's ‹ ›).
  send(text: string, source: OpsSource, fresh = false): void {
    const last = fresh ? null : (this.shown[this.shown.length - 1] ?? null);
    if (last?.role === "user") return; // a reply is owed first
    const user: ChatNode = { id: newId(), parent: last?.id ?? null, role: "user", text, created: Date.now() };
    add(this.tree, user);
    this.reply(user.id, source);
  }

  // Editing a message adds a sibling: the old message and everything after it stay one click away.
  edit(id: string, text: string, source: OpsSource): void {
    const old = this.tree.nodes[id];
    if (!old || old.role !== "user") return;
    const user: ChatNode = { id: newId(), parent: old.parent, role: "user", text, created: Date.now() };
    add(this.tree, user);
    this.reply(user.id, source);
  }

  retry(assistantId: string, source: OpsSource): void {
    const a = this.tree.nodes[assistantId];
    if (a?.parent) this.reply(a.parent, source);
  }

  // Continues a reply from one of its tokens, with `alternative` in that token's place.
  fork(assistantId: string, at: number, alternative: [string, number], source: OpsSource): void {
    const a = this.tree.nodes[assistantId];
    if (!a?.parent || !a.pieces) return;
    const pieces = forkPieces(a.pieces, at, alternative);
    const text = pieces.map((p) => p.text).join("");
    const node: ChatNode = {
      id: newId(),
      parent: a.parent,
      role: "assistant",
      text,
      created: Date.now(),
      pieces,
      thinking: a.thinking,
      thinkingOn: a.thinkingOn,
      branchAt: at,
      state: "waiting",
    };
    add(this.tree, node);
    void this.stream(node.id, [...messages(this.tree, a.parent), { role: "assistant", content: text }], true, source);
  }

  choose(id: string): void {
    if (this.running) return;
    choose(this.tree, id);
    this.save();
  }

  stop(): void {
    this.ctl?.abort();
  }

  private reply(userId: string, source: OpsSource): void {
    const node: ChatNode = { id: newId(), parent: userId, role: "assistant", text: "", created: Date.now(), pieces: [], thinking: "", thinkingOn: this.thinking, state: "waiting" };
    add(this.tree, node);
    void this.stream(node.id, messages(this.tree, userId), false, source);
  }

  private async stream(id: string, msgs: { role: string; content: string }[], continuing: boolean, source: OpsSource): Promise<void> {
    this.ctl?.abort();
    const ctl = new AbortController();
    this.ctl = ctl;
    this.running = id;
    this.problem = null;
    const started = performance.now();
    const node = () => this.tree.nodes[id];
    const lastUser = [...msgs].reverse().find((m) => m.role === "user")?.content ?? "";
    const body: Record<string, unknown> = {
      messages: msgs,
      stream: true,
      max_tokens: MAX_TOKENS,
      logprobs: true,
      top_logprobs: ALTERNATIVES,
      chat_template_kwargs: { enable_thinking: node()?.thinkingOn ?? this.thinking },
    };
    if (continuing) {
      body.continue_final_message = true;
      body.add_generation_prompt = false;
    }
    const behaviour = this.behaviour(source, lastUser);
    if (behaviour || this.progress) body.tunvord = { ...(behaviour ? { behaviour } : {}), ...(this.progress ? { progress: true } : {}) };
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
      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let cut: number;
        while ((cut = buffer.indexOf("\n\n")) >= 0) {
          const event = buffer.slice(0, cut);
          buffer = buffer.slice(cut + 2);
          for (const line of event.split("\n")) {
            if (!line.startsWith("data: ") || line === "data: [DONE]") continue;
            const c = readChunk(line.slice(6));
            const n = node();
            if (!c || !n) continue;
            if (c.error) throw new Error(c.error);
            if (c.id) n.requestId = c.id;
            if (c.reasoning) n.thinking = (n.thinking ?? "") + c.reasoning;
            if (c.content) {
              n.pieces = [...(n.pieces ?? []), { text: c.content, logprob: c.logprob, top: c.top }];
              n.text += c.content;
            }
            if (c.reasoning || c.content) n.state = "streaming";
            if (c.finish) n.finish = c.finish;
            if (c.tunvord) {
              const p = c.tunvord.prefill as { done?: unknown; of?: unknown } | undefined;
              if (p && typeof p.done === "number" && typeof p.of === "number") n.prefill = [p.done, p.of];
              if (Array.isArray(c.tunvord.monitors)) n.monitors = c.tunvord.monitors as MonitorResult[];
              if (c.tunvord.edited) n.edited = c.tunvord.edited as ChatNode["edited"];
            }
          }
        }
      }
      const n = node();
      if (n) n.state = "done";
    } catch (e) {
      const n = node();
      if (n) {
        if ((e as Error).name === "AbortError") n.state = "stopped";
        else {
          n.state = "failed";
          n.error = (e as Error).message;
        }
      }
    } finally {
      const n = node();
      if (n) n.ms = performance.now() - started;
      if (this.ctl === ctl) {
        this.ctl = null;
        this.running = null;
      }
      this.save();
    }
  }
}
