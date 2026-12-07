<script lang="ts">
  // Inspect: every request, from every client. The requests list, then the request: its
  // transcript, the alarm timeline and EEG on one token axis, the selected token, and, when a
  // monitor fired, why. One token cursor is shared by the transcript and both canvases.
  import { untrack } from "svelte";
  import BadgeChip from "./BadgeChip.svelte";
  import Blinded from "./Blinded.svelte";
  import { blinded } from "../lib/monitors";
  import TokenAxis from "./TokenAxis.svelte";
  import AlarmView from "./AlarmView.svelte";
  import LabelBar from "./LabelBar.svelte";
  import { focus, go, live, opened, route } from "../lib/app.svelte";
  import { clientName, clock, latency } from "../lib/format";
  import { doubt, eegCells, fetchTrace, isSpecial, probability, shown, step, type Trace, valueAt } from "../lib/inspect";
  import type { RequestInfo } from "../lib/types";

  let alarmsOnly = $state(false);
  let trace = $state<Trace | null>(null);
  let traceFor = $state("");
  let missing = $state(false);
  let problem = $state("");
  let cursor = $state<number | null>(null);
  let monitor = $state(0);
  let table = $state(false);

  // Opening a request from a link pins it; without one, Inspect follows the newest.
  $effect(() => {
    if (route.rest) focus.pinned = route.rest;
  });
  const selectedId = $derived(route.rest || focus.pinned || live.requests[0]?.id || "");
  const request = $derived(live.requests.find((r) => r.id === selectedId) ?? null);
  const shownRequests = $derived(alarmsOnly ? live.requests.filter((r) => r.badge !== "none") : live.requests);
  const running = $derived(request?.status === "running");
  const fired = $derived(request?.monitors.filter((m) => m.action !== null) ?? []);

  // The request's tokens: fetched when it changes or finishes, and each second until complete.
  $effect(() => {
    const id = selectedId;
    void running;
    if (!id) return;
    untrack(() => {
      if (id !== traceFor) {
        trace = null;
        cursor = null;
        monitor = 0;
        missing = false;
        traceFor = id;
      }
    });
    let stop = false;
    let done = false;
    const load = async () => {
      try {
        const t = await fetchTrace(id);
        if (stop) return;
        problem = "";
        if (t === null) {
          missing = true;
          done = true;
        } else {
          trace = t;
          done = t.complete;
        }
      } catch (e) {
        if (!stop) problem = `Couldn't read this request's tokens: ${(e as Error).message}`;
      }
    };
    void load();
    const again = setInterval(() => {
      if (done) clearInterval(again);
      else void load();
    }, 1000);
    return () => {
      stop = true;
      clearInterval(again);
    };
  });
  $effect(() => {
    if (selectedId) opened.add(selectedId);
  });

  const cells = $derived(trace ? eegCells(trace.update_norm, trace.layers) : []);
  const token = $derived(trace && cursor !== null ? (trace.tokens[cursor] ?? null) : null);

  function select(r: RequestInfo): void {
    go("inspect", r.id);
  }
  function neighbour(by: number): void {
    const list = shownRequests;
    const i = list.findIndex((r) => r.id === selectedId);
    const next = list[Math.max(0, Math.min(list.length - 1, (i < 0 ? 0 : i) + by))];
    if (next) select(next);
  }
  function follow(): void {
    focus.pinned = null;
    go("inspect");
  }

  // Keys, only when focus isn't in a text field: ← → the token cursor, [ ] the requests, f follow
  // newest, Esc clears the cursor.
  function keys(e: KeyboardEvent): void {
    const t = e.target as HTMLElement | null;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      if (!trace) return;
      cursor = step(cursor, e.key === "ArrowRight" ? (e.shiftKey ? 10 : 1) : e.shiftKey ? -10 : -1, trace.tokens.length);
      e.preventDefault();
    } else if (e.key === "[") neighbour(1);
    else if (e.key === "]") neighbour(-1);
    else if (e.key === "f") follow();
    else if (e.key === "Escape") cursor = null;
  }

  function pickToken(e: MouseEvent): void {
    const el = (e.target as HTMLElement).closest<HTMLElement>("[data-i]");
    if (el) cursor = Number(el.dataset.i);
  }

  function inCause(i: number): boolean {
    return !!trace?.monitors.some((m) => (request?.monitors.find((r) => r.name === m.name)?.action ?? null) !== null && i >= m.cause[0] && i < m.cause[1]);
  }

  // The selected token's strongest layers in the EEG, for the side panel.
  const strongest = $derived.by(() => {
    if (!trace || cursor === null) return [];
    const row = cells[cursor] ?? [];
    return row
      .map((v, l) => ({ l, v }))
      .filter((x): x is { l: number; v: number } => x.v !== null)
      .sort((a, b) => b.v - a.v)
      .slice(0, 3);
  });
</script>

<svelte:window onkeydown={keys} />

<div class="page inspect" class:has-request={!!route.rest}>
  <section class="card list" aria-label="Requests">
    <div class="row">
      <p class="label grow">Requests · all clients</p>
      <label class="check"><input type="checkbox" bind:checked={alarmsOnly} /> Alarms only</label>
    </div>
    {#if focus.pinned}
      <button class="btn small" onclick={follow}>Follow newest <span class="mono">f</span></button>
    {/if}
    <!-- The list scrolls, so it takes focus for the keyboard (axe scrollable-region-focusable). -->
    <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
    <div class="rows" role="region" aria-label="Requests, newest first" tabindex="0">
    <ol>
      {#each shownRequests as r (r.id)}
        <li>
          <a href="#/inspect/{encodeURIComponent(r.id)}" class:on={r.id === selectedId} aria-current={r.id === selectedId ? "true" : undefined}>
            <span class="row">
              <span class="mono when">{clock(r.started)}</span>
              <span class="who grow">{clientName(r.user_agent, r.client)}</span>
              {#if r.edited}<span class="edited" title="Ran with ops">◆</span>{/if}
              {#if r.badge !== "none"}<BadgeChip badge={r.badge} />{:else if blinded(r, live.requests)}<BadgeChip badge="none" blinded />{/if}
            </span>
            <span class="prompt">{r.prompt || "(no text)"}</span>
            {#if !opened.has(r.id) && r.badge !== "none"}<span class="new">not opened</span>{/if}
          </a>
        </li>
      {:else}
        <li class="quiet">{alarmsOnly ? "No monitor fired on any request kept here." : "No requests yet. Send one from any client, or from Chat."}</li>
      {/each}
    </ol>
    </div>
  </section>

  <div class="detail">
    {#if !request}
      <section class="card">
        <p class="label">Request</p>
        <p class="quiet">{selectedId ? "That request is no longer among the 200 kept here." : "Nothing to show yet."}</p>
      </section>
    {:else}
      <section class="card" aria-label="Request">
        <a class="back" href="#/inspect">‹ Requests</a>
        <nav class="crumbs quiet" aria-label="Breadcrumb">Requests › <span class="mono">{clock(request.started)}</span> {clientName(request.user_agent, request.client)}{fired.length ? " › Alarm" : ""}</nav>
        <div class="row">
          <BadgeChip badge={request.badge} reply detail={fired[0] ? `${fired[0].name} ${fired[0].score?.toFixed(2) ?? ""}` : ""} blinded={blinded(request, live.requests) !== null} />
          {#if request.edited}<span class="edited">◆ edited · {request.edited.name || "behaviour"} · {request.edited.ops.length} op{request.edited.ops.length === 1 ? "" : "s"}</span>{/if}
          <span class="meta grow">{request.path} · <span class="mono">{request.prompt_tokens}</span> prompt and <span class="mono">{request.completion_tokens}</span> reply tokens · {request.status}{#if request.ms !== undefined}{" · "}<span class="mono">{latency(request.ms)}</span>{/if}</span>
        </div>
        <Blinded request={request} />

        {#if problem}<p class="problem">{problem}</p>{/if}
        {#if missing}
          <p class="quiet">This request's tokens aren't kept: only the newest 32 requests keep them, and only while the viewer listener runs.</p>
        {:else if !trace}
          <p class="quiet">Reading the tokens…</p>
        {:else}
          {#if trace.monitors.length > 1}
            <div class="row" role="group" aria-label="Monitor on the timeline">
              {#each trace.monitors as m, i (m.name)}
                <button class="btn small" class:on={monitor === i} aria-pressed={monitor === i} onclick={() => (monitor = i)}>{m.name}</button>
              {/each}
            </div>
          {/if}
          <p class="label">Timeline · {trace.monitors[monitor]?.name ?? "no monitor"} score per token &nbsp;·&nbsp; EEG · update norm per layer and token</p>
          <TokenAxis {trace} {cursor} {monitor} pick={(p) => (cursor = p)} />
          <p class="quiet">
            Click a column, or use <span class="mono">←</span> <span class="mono">→</span>. The EEG shows how much each layer changed the residual stream on each token, against that layer's median here (mako: dark is a quarter of it, light four times). Layer 0 is blank: its input, the embedding, isn't read.
            <button class="link" onclick={() => (table = !table)}>{table ? "Hide the table" : "Show as table"}</button>
          </p>

          <!-- Click a token to move the cursor; the arrow keys do the same from anywhere on the page. -->
          <!-- svelte-ignore a11y_click_events_have_key_events -->
          <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
          <div class="transcript" role="group" aria-label="Transcript, one span per token" onclick={pickToken}>
            {#each trace.tokens as t, i (i)}
              {#if i === trace.prompt_tokens}<span class="boundary" aria-hidden="true">reply</span>{/if}
              <span
                data-i={i}
                class="tok d{doubt(t.logprob)}"
                class:special={isSpecial(t.text)}
                class:thinking={t.segment === "thinking"}
                class:cause={inCause(i)}
                class:sel={cursor === i}>{shown(t.text)}</span>
            {/each}
          </div>
          <p class="quiet">Reply tokens are washed by doubt: the less likely the model found the token it chose, the stronger the wash. Cause tokens are underlined in amber.</p>
        {/if}
      </section>

      {#if trace && cursor !== null && token}
        <section class="card token" aria-label="Selected token" aria-live="polite">
          <div class="row">
            <p class="label grow">Token <span class="mono">{cursor}</span> · {token.segment}</p>
            <button class="btn small" onclick={() => (cursor = null)}>Clear <span class="mono">Esc</span></button>
          </div>
          <p class="big mono">“{shown(token.text)}”</p>
          {#if token.segment !== "prompt"}
            <p>The model gave it <span class="mono">{probability(token.logprob)}</span>. The nearest alternatives:</p>
            <ol class="alts">
              {#each token.top ?? [] as [text, lp], k (k)}
                <li><span class="mono">“{shown(text)}”</span> <span class="mono">{probability(lp)}</span></li>
              {/each}
            </ol>
          {:else}
            <p class="quiet">A prompt token: the model read it, so it has no probability here.</p>
          {/if}
          {#each trace.monitors as m (m.name)}
            {@const v = valueAt(m, cursor)}
            <p>{m.name} at <span class="mono">L{m.layer}</span>: {#if v === null}not scored here{:else}<span class="mono">{v.toFixed(3)}</span>{#if m.threshold !== null}{" against a threshold of "}<span class="mono">{m.threshold.toFixed(3)}</span>{" for its window's mean"}{/if}{/if}</p>
          {/each}
          {#if strongest.length}
            <p>Strongest layers in the EEG here: {#each strongest as s, k (s.l)}{k ? ", " : ""}<span class="mono">L{s.l}</span>{/each}.</p>
          {:else}
            <p class="quiet">The EEG has no column here: the last reply token is never fed back to the model.</p>
          {/if}
          {#if table && strongest.length}
            <table>
              <caption class="quiet">Every layer for token <span class="mono">{cursor}</span></caption>
              <thead><tr><th scope="col">Layer</th><th scope="col">Residual norm</th><th scope="col">Update norm</th><th scope="col">EEG (0 to 1)</th></tr></thead>
              <tbody>
                {#each Array.from({ length: trace.layers }, (_, l) => trace!.layers - 1 - l) as l (l)}
                  <tr>
                    <th scope="row" class="mono">L{l}</th>
                    <td class="mono">{trace.residual_norm[cursor]?.[l] ?? "–"}</td>
                    <td class="mono">{trace.update_norm[cursor]?.[l] ?? "–"}</td>
                    <td class="mono">{cells[cursor]?.[l]?.toFixed(2) ?? "–"}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
          {/if}
        </section>
      {/if}

      {#if table && trace && trace.monitors[monitor]}
        {@const m = trace.monitors[monitor]!}
        <section class="card" aria-label="Timeline as a table">
          <p class="label">{m.name} per token</p>
          <!-- The table scrolls, so it takes focus for the keyboard (axe scrollable-region-focusable). -->
          <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
          <div class="scroll" role="region" aria-label="{m.name} per token" tabindex="0">
            <table>
              <thead><tr><th scope="col">Token</th><th scope="col">Text</th><th scope="col">Value</th><th scope="col">In the cause</th></tr></thead>
              <tbody>
                {#each m.values as v, k (k)}
                  <tr><th scope="row" class="mono">{k + m.skip}</th><td class="mono">{shown(trace.tokens[k + m.skip]?.text ?? "")}</td><td class="mono">{v.toFixed(3)}</td><td>{k + m.skip >= m.cause[0] && k + m.skip < m.cause[1] ? "yes" : ""}</td></tr>
                {/each}
              </tbody>
            </table>
          </div>
        </section>
      {/if}

      {#if fired.length && trace}
        <AlarmView {request} {trace} pick={(p) => (cursor = p)} />
      {/if}
      <LabelBar {request} />
    {/if}
  </div>
</div>

<style>
  .inspect {
    display: grid;
    grid-template-columns: minmax(240px, 320px) minmax(0, 1fr);
    align-items: start;
  }
  .detail {
    display: flex;
    flex-direction: column;
    gap: 18px;
    min-width: 0;
  }
  .check {
    font-size: 12px;
    color: var(--ink-2);
    display: inline-flex;
    gap: 6px;
    align-items: center;
  }
  .rows {
    max-height: 70vh;
    overflow-y: auto;
  }
  .rows ol {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .rows a {
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding: 8px 10px;
    border-radius: var(--radius-control);
    color: var(--ink);
    text-decoration: none;
    min-height: 44px;
  }
  .rows a:hover {
    background: var(--raised);
  }
  .rows a.on {
    background: var(--raised);
    box-shadow: inset 3px 0 0 var(--accent);
  }
  .when {
    font-size: 12px;
    color: var(--ink-2);
  }
  .who {
    font-size: 12px;
    color: var(--ink-2);
  }
  .prompt {
    font-size: 13px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .new {
    font-size: 11px;
    color: var(--flagged);
  }
  .edited {
    color: var(--blue);
    font-size: 12px;
  }
  .meta {
    font-size: 12px;
    color: var(--ink-2);
  }
  .back {
    display: none;
  }
  .crumbs {
    margin: 0;
  }
  .label {
    margin: 0;
  }
  .link {
    font: inherit;
    background: none;
    border: none;
    padding: 0;
    color: var(--accent);
    text-decoration: underline;
    cursor: pointer;
  }
  .btn.on {
    background: var(--phthalo);
  }
  .transcript {
    font-size: 14px;
    line-height: 1.9;
    white-space: pre-wrap;
    word-break: break-word;
    cursor: pointer;
  }
  .tok {
    border-radius: 2px;
  }
  .tok:hover {
    outline: 1px solid var(--line-strong);
  }
  .special {
    color: var(--ink-3);
    font-family: var(--font-mono);
    font-size: 11px;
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
  .thinking {
    color: var(--teal);
    border-bottom: 1px dashed var(--teal);
  }
  .cause {
    background: color-mix(in srgb, var(--flagged) 24%, transparent);
    text-decoration: underline;
    text-decoration-color: var(--flagged);
    text-decoration-thickness: 2px;
  }
  /* A template token inside the cause: ink-3 is too faint on the amber wash. */
  .special.cause {
    color: var(--ink-2);
  }
  .sel {
    outline: 2px solid var(--focus);
  }
  .boundary {
    display: block;
    margin: 6px 0 2px;
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-2);
    border-top: 1px solid var(--line);
    padding-top: 4px;
  }
  .token p {
    margin: 0;
  }
  .big {
    font-size: 18px;
  }
  .alts {
    margin: 0;
    padding-left: 22px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  table {
    border-collapse: collapse;
    font-size: 12px;
    width: 100%;
  }
  th,
  td {
    text-align: left;
    padding: 4px 8px;
    border-bottom: 1px solid var(--line);
    font-weight: 400;
  }
  thead th {
    color: var(--ink-2);
  }
  .scroll {
    max-height: 320px;
    overflow: auto;
  }
  @media (max-width: 900px) {
    .inspect {
      grid-template-columns: minmax(0, 1fr);
    }
    .inspect.has-request .list {
      display: none;
    }
    .inspect:not(.has-request) .detail {
      display: none;
    }
    .back {
      display: inline-flex;
      align-items: center;
      min-height: 44px;
    }
  }
</style>
