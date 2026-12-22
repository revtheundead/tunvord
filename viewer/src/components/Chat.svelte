<script lang="ts">
  import Swap from "./ui/Swap.svelte";
  import { onMount, tick } from "svelte";
  import { chat, live, playground, route } from "../lib/app.svelte";
  import { badgeOf, siblings, type ChatNode } from "../lib/chat";
  import { doubt, isSpecial, probability, shown } from "../lib/trace";
  import BadgeChip from "./BadgeChip.svelte";
  import Markdown from "./Markdown.svelte";
  import Checkbox from "./ui/Checkbox.svelte";
  import Disclosure from "./ui/Disclosure.svelte";
  import EmptyState from "./ui/EmptyState.svelte";
  import { starts } from "../lib/markdown";
  import { depart, fromControl, land, origin, reduced, rise } from "../lib/motion";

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
    depart(document.getElementById("message"));
    chat.send(text, playground);
  }

  // A sent message comes from the box it was typed in (Overview's "Ask the model" included). A
  // reply continued from a fork keeps its text still, and the chosen alternative moves from the
  // forks list to the branch point. Anything else, such as switching branches, rises in place.
  let forked = false;
  function arrive(node: Element, n: ChatNode) {
    if (n.role === "user") return origin(node, { named: true, part: ".bubble" });
    if (!forked || n.branchAt === undefined) return rise(node);
    forked = false;
    void tick().then(() => land(node.querySelector<HTMLElement>(`[data-i="${n.branchAt}"]`), node.querySelector(".branch")));
    return { duration: 0 };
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
    depart(document.getElementById(`edit-${editing.id}`));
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

  function continueFrom(e: MouseEvent, alt: [string, number]): void {
    if (!fork || chat.running) return;
    depart((e.currentTarget as HTMLElement).querySelector(".word"));
    forked = true;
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
    if (n && atEnd) void tick().then(() => scrollTo({ top: document.documentElement.scrollHeight, behavior: reduced() ? "instant" : "smooth" }));
  });
</script>

<svelte:window onscroll={onScroll} />

<div class="page chat">
  <div class="talk">
    {#if chat.shown.length === 0}
      <EmptyState title="Ask the served model anything" glyph="◌">Each word of a reply is tinted by how sure the model was of it. Click a tinted word to see what it nearly said, and continue from there as a branch.</EmptyState>
    {/if}

    <ol class="messages" aria-label="Conversation">
      {#each chat.shown as n (n.id)}
        {@const sib = siblings(chat.tree, n.id)}
        <li class="msg {n.role}" aria-busy={n.state === "waiting" || n.state === "streaming"} in:arrive={n}>
          {#if n.role === "user"}
            {#if editing?.id === n.id}
              <form class="edit" onsubmit={saveEdit}>
                <label class="label" for="edit-{n.id}">Edit your message</label>
                <textarea id="edit-{n.id}" class="input" bind:value={editing.text} rows="3"></textarea>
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
                {#if !chat.recorded}<button class="btn small quiet" onclick={() => (editing = { id: n.id, text: n.text })} disabled={!!chat.running}>Edit</button>{/if}
              </div>
            {/if}
          {:else}
            <div class="head row">
              <span class="label">assistant{n.branchAt !== undefined ? " · branch" : ""}</span>
              {#if n.state === "done"}
                <span class="fade-in"><BadgeChip badge={badgeFor(n)} detail={badgeDetail(n)} reply /></span>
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
              <Disclosure tone="thinking" summary={`Thinking${n.thinking ? ` · ${n.thinking.length} characters` : ""}`}>
                <p class="thought">{n.thinking || "…"}</p>
              </Disclosure>
            {/if}

            {#if n.state === "waiting" && !n.pieces?.length}
              <p class="quiet" aria-live="polite">
                {#if n.prefill}Reading the prompt: <span class="mono"><Swap value={n.prefill[0]} /></span> of <span class="mono">{n.prefill[1]}</span> tokens{:else}Waiting for the first token…{/if}
              </p>
            {/if}
            {@const texts = (n.pieces ?? []).map((p) => p.text)}
            <!-- Click a word for its forks; the keys do the same from the focused reply. -->
            <!-- svelte-ignore a11y_click_events_have_key_events -->
            <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
            <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
            <div
              id="reply-{n.id}"
              class="reply"
              class:stream={n.state === "streaming" || n.state === "waiting"}
              role="group"
              aria-label="Reply, one span per token. Arrow keys move, Enter shows what the model nearly said."
              tabindex="0"
              onclick={(e) => pickToken(e, n)}
              onkeydown={(e) => replyKey(e, n)}>
              <Markdown text={texts.join("")} starts={starts(texts)}>
                {#snippet piece(i, t)}{#if i === n.branchAt && t === texts[i]?.slice(0, t.length)}<span class="branch" title="Branch point" role="img" aria-label="Branch point">{@render forkMark()}</span>{/if}<span
                    data-i={i}
                    class="tok d{doubt(n.pieces?.[i]?.logprob)}"
                    class:sel={cursor?.id === n.id && cursor.at === i}
                    class:open={fork?.id === n.id && fork.at === i}>{t}</span>{/snippet}
              </Markdown>
            </div>
            {#if n.state === "failed"}
              <p class="problem" in:fromControl>The reply failed: {n.error}</p>
            {:else if n.state === "stopped"}
              <p class="quiet">Stopped.</p>
            {/if}

            {#if fork?.id === n.id && forkPiece}
              <div class="card forks" in:rise aria-label="Forks" bind:this={forksEl} onkeydown={forksKey} role="dialog" tabindex="-1">
                <div class="row">
                  <p class="label grow">Forks · token <span class="mono">{fork.at}</span> · “<span class="mono">{shown(forkPiece.text)}</span>” <span class="mono">p {probability(forkPiece.logprob)}</span></p>
                  <button class="btn small" onclick={() => (fork = null)}>Close <span class="mono">Esc</span></button>
                </div>
                {#if forkPiece.top.length}
                  <ul class="alts">
                    {#each forkPiece.top as alt (alt[0])}
                      {@const ends = isSpecial(alt[0])}
                      <li>
                        <button class="alt" disabled={ends || !!chat.running || !!chat.recorded} onclick={(e) => continueFrom(e, alt)}>
                          <span class="mono word" class:chosen={alt[0] === forkPiece.text}>{shown(alt[0])}</span>
                          <span class="bar" style:width="{Math.round(Math.exp(alt[1]) * 100)}%" aria-hidden="true"></span>
                          <span class="mono p">{probability(alt[1])}</span>
                          <span class="act">{ends ? "ends the reply" : chat.recorded ? (alt[0] === forkPiece.text ? "chosen" : "") : alt[0] === forkPiece.text ? "Continue from here" : `Continue from “${shown(alt[0])}”`}</span>
                        </button>
                      </li>
                    {/each}
                    <li class="other"><span class="mono word">other</span><span class="mono p">{probability(Math.log(remainder(forkPiece.top) || 1e-9))}</span></li>
                  </ul>
                  <p class="quiet"><span class="mono">↑</span> <span class="mono">↓</span> choose · <span class="mono">Enter</span> continue · <span class="mono">Esc</span> close. Continuing keeps the text before this token, puts your choice in its place and lets the model carry on, as a new branch.</p>
                {:else}
                  <p class="quiet">This piece of text came from several tokens at once, so it has no single set of alternatives.</p>
                {/if}
                {#if n.requestId}<a href="#/requests/{encodeURIComponent(n.requestId)}">Open this request</a>{/if}
              </div>
            {/if}

            <div class="row tools">
              {#if sib.count > 1}{@render switcher(sib, "reply")}{/if}
              {#if n.state !== "waiting" && n.state !== "streaming" && !chat.recorded}
                <button class="btn small quiet" onclick={() => chat.retry(n.id, playground)} disabled={!!chat.running}>Try again</button>
              {/if}
              {#if n.requestId && n.state === "done" && !chat.recorded}
                <a class="small" href="#/requests/{encodeURIComponent(n.requestId)}">Open request</a>
              {/if}
            </div>
          {/if}
        </li>
      {/each}
    </ol>

    {#if chat.problem}<p class="problem" in:fromControl>{chat.problem}</p>{/if}

    {#if chat.recorded}
      <section class="card composer recorded" aria-label="About this recording">
        <p class="label">Recorded conversation</p>
        <p>
          These replies were recorded from {chat.recorded.model ?? "the model"} on a laptop CPU on <span class="mono">{chat.recorded.recorded.slice(0, 10)}</span>, with each token's confidence and its alternatives. No model runs in this page, so nothing new can be sent or continued here.
        </p>
        <p class="quiet">Switch branches with ‹ ›; one reply continues from a less likely token, marked <span class="branch" role="img" aria-label="with a fork">{@render forkMark()}</span>. Select any token to see what else the model weighed there. <a href="https://github.com/revtheundead/tunvord">Get tunvord</a> to chat with a model on your own machine.</p>
      </section>
    {:else}
    <form class="card composer" onsubmit={send}>
      <label class="label" for="message">Message</label>
      <textarea id="message" class="input" bind:value={draft} rows="2" placeholder="Ask the model" onkeydown={composerKey}></textarea>
      <div class="row">
        <Checkbox bind:checked={chat.thinking} label="Think first" onchange={() => chat.save()} />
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
    {/if}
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

<!-- The branch point: a fork drawn, not the ⑂ character, which many fonts lack. -->
{#snippet forkMark()}<svg viewBox="0 0 10 12" width="0.7em" height="0.85em" aria-hidden="true"><path d="M3 11.5V0.5M3 8.5C3 5.5 7.5 6.5 7.5 0.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" /></svg>{/snippet}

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
    grid-template-columns: minmax(0, 920px) minmax(260px, 320px);
    justify-content: center;
    align-items: start;
    column-gap: calc(var(--gap) * 1.5);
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
  .side p {
    margin: 0;
    font-size: var(--t-ui);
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
    border-radius: var(--radius-panel) var(--radius-panel) 4px var(--radius-panel);
    font-size: var(--t-read);
    line-height: var(--lh-read);
    white-space: pre-wrap;
    word-break: break-word;
  }
  .edit {
    width: min(100%, 560px);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .tools {
    gap: 8px;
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
  .thought {
    margin: 0;
    white-space: pre-wrap;
    font-size: var(--t-ui);
  }
  .label {
    margin: 0;
  }
  .reply {
    cursor: pointer;
    border-radius: var(--radius-control);
  }
  .reply :global(.md) {
    line-height: 1.75;
  }
  /* Streamed tokens rise from 40% to full opacity in place, batched by the frame they arrive in. */
  .stream .tok {
    animation: tv-token var(--quick) var(--ease-out);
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
    background: color-mix(in srgb, var(--accent) 14%, transparent);
    border-radius: 3px;
    padding: 0 3px;
    margin: 0 3px 0 2px;
    display: inline-block;
    line-height: 1;
    vertical-align: 0;
    animation: tv-fade var(--standard) var(--ease-out);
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
  @media (prefers-reduced-motion: reduce) {
    .stream .tok {
      animation: none;
    }
  }
  @media (max-width: 900px) {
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
