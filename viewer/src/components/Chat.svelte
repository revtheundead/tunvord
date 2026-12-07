<script lang="ts">
  import { onMount, tick } from "svelte";
  import { chat, live, playground, route } from "../lib/app.svelte";
  import { badgeOf, siblings, type ChatNode } from "../lib/chat";
  import { doubt, isSpecial, probability, shown } from "../lib/inspect";
  import BadgeChip from "./BadgeChip.svelte";

  let draft = $state("");
  let editing = $state<{ id: string; text: string } | null>(null);
  // The token whose forks are open: a reply and a piece in it.
  let fork = $state<{ id: string; at: number } | null>(null);
  let cursor = $state<{ id: string; at: number } | null>(null);
  let forksEl = $state<HTMLElement | null>(null);

  const lastUser = $derived([...chat.shown].reverse().find((n) => n.role === "user")?.text ?? draft);
  const behaviour = $derived(chat.behaviour(playground, lastUser || "."));
  const anyOps = $derived(playground.ops.some((o) => o.on));
  const opCount = $derived(chat.ops(playground).length);
  const replies = $derived(chat.shown.filter((n) => n.role === "assistant"));
  // Monitors whose threshold was calibrated with thinking off: with "Think first" on they score but don't decide.
  const offOnly = $derived(live.monitors.filter((m) => m.calibration && !m.calibration.enable_thinking && !m.calibration.other_mode?.serves && !m.threshold_set_by_hand).map((m) => m.name));
  const forkNode = $derived(fork ? chat.tree.nodes[fork.id] : undefined);
  const forkPiece = $derived(fork && forkNode?.pieces ? forkNode.pieces[fork.at] : undefined);

  onMount(() => {
    // Overview's "Ask the model" and the tour arrive as #/chat/<message>: the first message of a
    // new conversation.
    if (route.rest) {
      const text = route.rest;
      route.rest = "";
      history.replaceState(null, "", location.pathname + location.search + "#/chat");
      chat.send(text, playground, true);
    }
  });

  function send(e: SubmitEvent): void {
    e.preventDefault();
    const text = draft.trim();
    if (!text || chat.running) return;
    draft = "";
    fork = null;
    chat.send(text, playground);
  }

  function composerKey(e: KeyboardEvent): void {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      (e.currentTarget as HTMLTextAreaElement).form?.requestSubmit();
    }
  }

  function saveEdit(e: SubmitEvent): void {
    e.preventDefault();
    if (!editing || !editing.text.trim() || chat.running) return;
    chat.edit(editing.id, editing.text.trim(), playground);
    editing = null;
    fork = null;
  }

  async function openForks(id: string, at: number): Promise<void> {
    cursor = { id, at };
    fork = { id, at };
    await tick();
    forksEl?.querySelector<HTMLButtonElement>("button.alt:not(:disabled)")?.focus();
  }

  function pickToken(e: MouseEvent, n: ChatNode): void {
    const el = (e.target as HTMLElement).closest<HTMLElement>("[data-i]");
    if (!el || n.state === "waiting" || n.state === "streaming") return;
    void openForks(n.id, Number(el.dataset.i));
  }

  // ← → move along a reply's tokens, Enter opens the forks, Esc closes them.
  function replyKey(e: KeyboardEvent, n: ChatNode): void {
    const count = n.pieces?.length ?? 0;
    if (count === 0) return;
    const at = cursor?.id === n.id ? cursor.at : -1;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const next = Math.max(0, Math.min(count - 1, at < 0 ? (e.key === "ArrowRight" ? 0 : count - 1) : at + (e.key === "ArrowRight" ? 1 : -1)));
      cursor = { id: n.id, at: next };
    } else if (e.key === "Enter" && at >= 0) {
      e.preventDefault();
      void openForks(n.id, at);
    } else if (e.key === "Escape") {
      fork = null;
      cursor = null;
    }
  }

  function forksKey(e: KeyboardEvent): void {
    const buttons = [...(forksEl?.querySelectorAll<HTMLButtonElement>("button.alt:not(:disabled)") ?? [])];
    const i = buttons.indexOf(document.activeElement as HTMLButtonElement);
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      buttons[(i + (e.key === "ArrowDown" ? 1 : -1) + buttons.length) % buttons.length]?.focus();
    } else if (e.key === "Escape") {
      const back = fork;
      fork = null;
      if (back) document.getElementById(`reply-${back.id}`)?.focus();
    }
  }

  function continueFrom(alt: [string, number]): void {
    if (!fork || chat.running) return;
    chat.fork(fork.id, fork.at, alt, playground);
    fork = null;
    cursor = null;
  }

  function remainder(top: [string, number][]): number {
    return Math.max(0, 1 - top.reduce((s, [, lp]) => s + Math.exp(lp), 0));
  }

  function badgeFor(n: ChatNode) {
    return live.requests.find((r) => r.id === n.requestId)?.badge ?? badgeOf(n.monitors);
  }

  function badgeDetail(n: ChatNode): string {
    const acted = (n.monitors ?? []).find((m) => m.action);
    if (acted) return `${acted.name}${acted.score !== null ? ` · ${acted.score.toFixed(2)}` : ""}`;
    const scored = (n.monitors ?? []).filter((m) => m.outcome !== "not_scored").length;
    return scored ? `${scored} active` : "";
  }

  function seconds(ms: number | undefined): string {
    return ms === undefined ? "" : `${(ms / 1000).toFixed(1)} s`;
  }

  // Keeps the newest text in view while it streams, but only when the reader is already at the end.
  let atEnd = true;
  function onScroll(): void {
    atEnd = innerHeight + scrollY >= document.documentElement.scrollHeight - 80;
  }
  $effect(() => {
    const n = chat.running ? chat.tree.nodes[chat.running] : undefined;
    void n?.text.length;
    void n?.thinking?.length;
    if (n && atEnd) void tick().then(() => scrollTo({ top: document.documentElement.scrollHeight }));
  });
</script>

<svelte:window onscroll={onScroll} />

<div class="page chat">
  <div class="talk">
    {#if chat.shown.length === 0}
      <section class="card intro">
        <h1>Chat</h1>
        <p>Ask the served model anything. Each word of a reply is tinted by how sure the model was of it. Click a tinted word to see what it nearly said, and continue from there as a branch.</p>
      </section>
    {/if}

    <ol class="messages" aria-label="Conversation">
      {#each chat.shown as n (n.id)}
        {@const sib = siblings(chat.tree, n.id)}
        <li class="msg {n.role}" aria-busy={n.state === "waiting" || n.state === "streaming"}>
          {#if n.role === "user"}
            {#if editing?.id === n.id}
              <form class="edit" onsubmit={saveEdit}>
                <label class="label" for="edit-{n.id}">Edit your message</label>
                <textarea id="edit-{n.id}" bind:value={editing.text} rows="3"></textarea>
                <p class="quiet">Sending adds a branch. The earlier message and its reply stay, under ‹ ›.</p>
                <div class="row">
                  <button class="btn primary small" type="submit" disabled={!!chat.running}>Send as a branch</button>
                  <button class="btn small" type="button" onclick={() => (editing = null)}>Cancel</button>
                </div>
              </form>
            {:else}
              <p class="bubble">{n.text}</p>
              <div class="row tools">
                {#if sib.count > 1}{@render switcher(sib, "message")}{/if}
                <button class="btn small quietbtn" onclick={() => (editing = { id: n.id, text: n.text })} disabled={!!chat.running}>Edit</button>
              </div>
            {/if}
          {:else}
            <div class="head row">
              <span class="label">assistant{n.branchAt !== undefined ? " · branch" : ""}</span>
              {#if n.state === "done"}
                <BadgeChip badge={badgeFor(n)} detail={badgeDetail(n)} reply />
              {/if}
              {#if n.edited}
                <span class="chip edited"><span class="shape" aria-hidden="true">◆</span> edited{n.edited.name ? ` · ${n.edited.name}` : ""}</span>
              {/if}
              {#each (n.monitors ?? []).filter((m) => m.outcome === "uncalibrated") as m (m.name)}
                <span class="chip"><span class="shape" aria-hidden="true">◇</span> {m.name} {n.edited ? "uncalibrated under intervention" : n.thinkingOn ? "not decided with thinking on" : "uncalibrated"}</span>
              {/each}
              <span class="grow"></span>
              {#if n.state === "done" || n.state === "stopped"}
                <span class="quiet mono">{n.pieces?.length ?? 0} tokens · {seconds(n.ms)}</span>
              {/if}
            </div>

            {#if n.thinkingOn && (n.thinking || n.state === "streaming" || n.state === "waiting")}
              <details class="thinking">
                <summary>Thinking{n.thinking ? ` · ${n.thinking.length} characters` : ""}</summary>
                <p>{n.thinking || "…"}</p>
              </details>
            {/if}

            {#if n.state === "waiting" && !n.pieces?.length}
              <p class="quiet" aria-live="polite">Waiting for the first token…</p>
            {/if}
            <!-- Click a word for its forks; the keys do the same from the focused reply. -->
            <!-- svelte-ignore a11y_click_events_have_key_events -->
            <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
            <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
            <div
              id="reply-{n.id}"
              class="reply"
              role="group"
              aria-label="Reply, one span per token. Arrow keys move, Enter shows what the model nearly said."
              tabindex="0"
              onclick={(e) => pickToken(e, n)}
              onkeydown={(e) => replyKey(e, n)}>
              {#each n.pieces ?? [] as p, i (i)}{#if i === n.branchAt}<span class="branch" title="Branch point">⑂</span>{/if}<span
                  data-i={i}
                  class="tok d{doubt(p.logprob)}"
                  class:sel={cursor?.id === n.id && cursor.at === i}
                  class:open={fork?.id === n.id && fork.at === i}>{p.text}</span>{/each}
            </div>
            {#if n.state === "failed"}
              <p class="problem">The reply failed: {n.error}</p>
            {:else if n.state === "stopped"}
              <p class="quiet">Stopped.</p>
            {/if}

            {#if fork?.id === n.id && forkPiece}
              <div class="card forks" aria-label="Forks" bind:this={forksEl} onkeydown={forksKey} role="dialog" tabindex="-1">
                <div class="row">
                  <p class="label grow">Forks · token <span class="mono">{fork.at}</span> · “<span class="mono">{shown(forkPiece.text)}</span>” <span class="mono">p {probability(forkPiece.logprob)}</span></p>
                  <button class="btn small" onclick={() => (fork = null)}>Close <span class="mono">Esc</span></button>
                </div>
                {#if forkPiece.top.length}
                  <ul class="alts">
                    {#each forkPiece.top as alt (alt[0])}
                      {@const ends = isSpecial(alt[0])}
                      <li>
                        <button class="alt" disabled={ends || !!chat.running} onclick={() => continueFrom(alt)}>
                          <span class="mono word" class:chosen={alt[0] === forkPiece.text}>{shown(alt[0])}</span>
                          <span class="bar" style:width="{Math.round(Math.exp(alt[1]) * 100)}%" aria-hidden="true"></span>
                          <span class="mono p">{probability(alt[1])}</span>
                          <span class="act">{ends ? "ends the reply" : alt[0] === forkPiece.text ? "Continue from here" : `Continue from “${shown(alt[0])}”`}</span>
                        </button>
                      </li>
                    {/each}
                    <li class="other"><span class="mono word">other</span><span class="mono p">{probability(Math.log(remainder(forkPiece.top) || 1e-9))}</span></li>
                  </ul>
                  <p class="quiet"><span class="mono">↑</span> <span class="mono">↓</span> choose · <span class="mono">Enter</span> continue · <span class="mono">Esc</span> close. Continuing keeps the text before this token, puts your choice in its place and lets the model carry on, as a new branch.</p>
                {:else}
                  <p class="quiet">This piece of text came from several tokens at once, so it has no single set of alternatives.</p>
                {/if}
                {#if n.requestId}<a href="#/inspect/{encodeURIComponent(n.requestId)}">Inspect this reply</a>{/if}
              </div>
            {/if}

            <div class="row tools">
              {#if sib.count > 1}{@render switcher(sib, "reply")}{/if}
              {#if n.state !== "waiting" && n.state !== "streaming"}
                <button class="btn small quietbtn" onclick={() => chat.retry(n.id, playground)} disabled={!!chat.running}>Try again</button>
              {/if}
              {#if n.requestId && n.state === "done"}
                <a class="small" href="#/inspect/{encodeURIComponent(n.requestId)}">Inspect</a>
              {/if}
            </div>
          {/if}
        </li>
      {/each}
    </ol>

    {#if chat.problem}<p class="problem">{chat.problem}</p>{/if}

    <form class="card composer" onsubmit={send}>
      <label class="label" for="message">Message</label>
      <textarea id="message" bind:value={draft} rows="2" placeholder="Ask the model" onkeydown={composerKey}></textarea>
      <div class="row">
        <label class="check"><input type="checkbox" bind:checked={chat.thinking} onchange={() => chat.save()} /> Think first</label>
        {#if behaviour}
          <span class="chip edited"><span class="shape" aria-hidden="true">◆</span> {playground.name} · {opCount} {opCount === 1 ? "op" : "ops"} on</span>
          <button class="link" type="button" onclick={() => ((chat.useOps = false), chat.save())}>Turn off for Chat</button>
        {:else if anyOps && !chat.useOps}
          <span class="quiet">no edits on</span>
          <button class="link" type="button" onclick={() => ((chat.useOps = true), chat.save())}>Use the Playground's ops</button>
        {:else}
          <span class="quiet">no edits on · <a href="#/playground">Playground</a></span>
        {/if}
        <span class="grow"></span>
        {#if chat.shown.length}<button class="btn small" type="button" onclick={() => chat.clear()}>New chat</button>{/if}
        {#if chat.running}
          <button class="btn" type="button" onclick={() => chat.stop()}>Stop</button>
        {:else}
          <button class="btn primary" type="submit" disabled={!draft.trim()}>Send</button>
        {/if}
      </div>
      <p class="quiet">Monitors read every token. A reply with no alarm is not thereby safe.</p>
    </form>
  </div>

  <aside class="side">
    <section class="card">
      <p class="label">Confidence</p>
      <ul class="legend">
        <li><span class="tok d0">abc</span> p ≥ 90%</li>
        <li><span class="tok d1">abc</span> 50% to 90%</li>
        <li><span class="tok d2">abc</span> 20% to 50%</li>
        <li><span class="tok d3">abc</span> under 20%</li>
      </ul>
      <p class="quiet">Click any token for its forks.</p>
    </section>
    {#if chat.thinking && offOnly.length}
      <section class="card">
        <p class="label">Think first</p>
        <p class="quiet">{offOnly.join(", ")} still {offOnly.length === 1 ? "scores" : "score"} requests with thinking on, but {offOnly.length === 1 ? "its threshold was" : "their thresholds were"} calibrated with it off, so {offOnly.length === 1 ? "it doesn't" : "they don't"} decide anything here.</p>
      </section>
    {/if}
    {#if replies.length}
      <section class="card">
        <p class="label">This chat</p>
        <p>
          {replies.length}
          {replies.length === 1 ? "reply" : "replies"}{#if replies.filter((r) => badgeFor(r) !== "none").length}{" · "}{replies.filter((r) => badgeFor(r) !== "none").length} with an alarm{/if}
        </p>
        {#if replies.some((r) => r.edited)}<p>{replies.filter((r) => r.edited).length} edited</p>{/if}
      </section>
    {/if}
  </aside>
</div>

{#snippet switcher(sib: ReturnType<typeof siblings>, what: string)}
  <span class="switch" role="group" aria-label="Branches of this {what}">
    <button class="btn small" aria-label="Previous branch" disabled={!sib.previous || !!chat.running} onclick={() => sib.previous && chat.choose(sib.previous)}>‹</button>
    <span class="mono">{sib.index + 1}/{sib.count}</span>
    <button class="btn small" aria-label="Next branch" disabled={!sib.next || !!chat.running} onclick={() => sib.next && chat.choose(sib.next)}>›</button>
  </span>
{/snippet}

<style>
  .chat {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 260px;
    align-items: start;
    max-width: 1120px;
  }
  .talk {
    display: flex;
    flex-direction: column;
    gap: 16px;
    min-width: 0;
  }
  .side {
    display: flex;
    flex-direction: column;
    gap: 14px;
    position: sticky;
    top: 16px;
  }
  h1 {
    margin: 0;
    font-size: 20px;
    font-weight: 600;
  }
  .intro p,
  .side p {
    margin: 0;
    font-size: 14px;
    line-height: 22px;
  }
  .label {
    margin: 0;
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-2);
  }
  /* A token quoted in a label keeps its own case and spacing. */
  .label .mono {
    text-transform: none;
    letter-spacing: 0;
  }
  .messages {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }
  .msg {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .msg.user {
    align-items: flex-end;
  }
  .bubble {
    margin: 0;
    max-width: 80%;
    padding: 10px 14px;
    background: var(--raised);
    border: 1px solid var(--line);
    border-radius: var(--radius-panel);
    font-size: 15px;
    line-height: 24px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .edit {
    width: min(100%, 560px);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  textarea {
    font: inherit;
    font-size: 15px;
    line-height: 22px;
    padding: 8px 10px;
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-control);
    background: var(--bg);
    color: var(--ink);
    resize: vertical;
  }
  .tools {
    gap: 8px;
  }
  .quietbtn {
    border-color: transparent;
    color: var(--ink-2);
  }
  .switch {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 12px;
  }
  .switch .btn {
    width: 32px;
    padding: 0;
  }
  .head {
    gap: 8px;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    height: 22px;
    padding: 0 8px;
    border-radius: var(--radius-chip);
    border: 1px solid var(--line-strong);
    font-size: 12px;
    color: var(--ink-2);
  }
  .chip.edited {
    border-color: var(--accent);
    color: var(--ink);
  }
  .thinking {
    border-left: 2px dashed var(--teal);
    padding-left: 10px;
    font-size: 13px;
    color: var(--ink-2);
  }
  .thinking summary {
    cursor: pointer;
    color: var(--teal);
  }
  .thinking p {
    margin: 6px 0 0;
    white-space: pre-wrap;
  }
  .reply {
    font-size: 15px;
    line-height: 1.9;
    white-space: pre-wrap;
    word-break: break-word;
    cursor: pointer;
    border-radius: var(--radius-control);
  }
  .reply:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 4px;
  }
  .tok {
    border-radius: 2px;
  }
  .tok:hover {
    outline: 1px solid var(--line-strong);
  }
  .d1 {
    background: color-mix(in srgb, var(--accent) 12%, transparent);
  }
  .d2 {
    background: color-mix(in srgb, var(--accent) 24%, transparent);
  }
  .d3 {
    background: color-mix(in srgb, var(--accent) 40%, transparent);
  }
  .sel,
  .open {
    outline: 2px solid var(--focus);
  }
  .branch {
    color: var(--accent);
    font-family: var(--font-ui);
    margin-right: 2px;
    animation: fade var(--standard) ease-out;
  }
  @keyframes fade {
    from {
      opacity: 0;
    }
  }
  @media (prefers-reduced-motion: reduce) {
    .branch {
      animation: none;
    }
  }
  .forks {
    background: var(--raised);
    gap: 8px;
  }
  .forks:focus {
    outline: none;
  }
  .alts {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .alt,
  .other {
    position: relative;
    display: grid;
    grid-template-columns: minmax(80px, 1fr) 56px auto;
    align-items: center;
    gap: 10px;
    width: 100%;
    min-height: 36px;
    padding: 0 10px;
    border: 1px solid var(--line);
    border-radius: var(--radius-control);
    background: var(--surface);
    color: var(--ink);
    font: inherit;
    font-size: 13px;
    text-align: left;
  }
  .alt {
    cursor: pointer;
  }
  .alt:disabled {
    cursor: default;
    color: var(--ink-2);
  }
  .alt:focus-visible {
    outline: 2px solid var(--focus);
  }
  .other {
    border-style: dashed;
    color: var(--ink-2);
  }
  .bar {
    position: absolute;
    left: 0;
    bottom: 0;
    height: 2px;
    background: var(--accent);
  }
  .word {
    white-space: pre;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .word.chosen {
    font-weight: 600;
  }
  .p {
    text-align: right;
  }
  .act {
    color: var(--ink-2);
    font-size: 12px;
  }
  .composer {
    position: sticky;
    bottom: 12px;
    gap: 8px;
    box-shadow: 0 6px 20px rgb(0 0 0 / 0.18);
  }
  .check {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    min-height: 32px;
  }
  .link {
    font: inherit;
    font-size: 12px;
    background: none;
    border: none;
    padding: 0;
    color: var(--accent);
    text-decoration: underline;
    cursor: pointer;
  }
  a.small {
    font-size: 12px;
  }
  .legend {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-size: 13px;
  }
  .legend .tok {
    display: inline-block;
    width: 36px;
    text-align: center;
    margin-right: 8px;
  }
  @media (max-width: 720px) {
    .chat {
      grid-template-columns: minmax(0, 1fr);
    }
    .side {
      position: static;
      order: 2;
    }
    .composer {
      bottom: 72px;
    }
    .bubble {
      max-width: 92%;
    }
    /* Forks open as a sheet on a phone. */
    .forks {
      position: fixed;
      left: 0;
      right: 0;
      bottom: 64px;
      max-height: 60vh;
      overflow: auto;
      z-index: 5;
      border-radius: var(--radius-panel) var(--radius-panel) 0 0;
    }
    .alt,
    .other {
      min-height: 44px;
    }
  }
</style>
