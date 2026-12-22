<script lang="ts">
  // Requests: every request, from every client. The requests list, then the request: its
  // transcript, the alarm timeline and EEG on one token axis, the selected token, and, when a
  // monitor fired, why. One token cursor is shared by the transcript and both canvases.
  import { freshAlarm } from "../lib/live.svelte";
  import { untrack } from "svelte";
  import BadgeChip from "./BadgeChip.svelte";
  import Blinded from "./Blinded.svelte";
  import { blinded } from "../lib/monitors";
  import TokenAxis from "./TokenAxis.svelte";
  import AlarmView from "./AlarmView.svelte";
  import LabelBar from "./LabelBar.svelte";
  import { focus, go, live, opened, route } from "../lib/app.svelte";
  import Markdown from "./Markdown.svelte";
  import Info from "./ui/Info.svelte";
  import EmptyState from "./ui/EmptyState.svelte";
  import Segmented from "./ui/Segmented.svelte";
  import Skeleton from "./ui/Skeleton.svelte";
  import TableScroll from "./ui/TableScroll.svelte";
  import Toggle from "./ui/Toggle.svelte";
  import { starts as startsOf } from "../lib/markdown";
  import { fromControl, glide, grow, leave, rise, stagger, swap } from "../lib/motion";
  import { clientName, clock, latency } from "../lib/format";
  import { doubt, eegCells, fetchTrace, isSpecial, probability, shown, stepOver, thinkingSpan, type Trace, valueAt } from "../lib/trace";
  import type { RequestInfo } from "../lib/types";

  let alarmsOnly = $state(false);
  let trace = $state<Trace | null>(null);
  let traceFor = $state("");
  let missing = $state(false);
  let problem = $state("");
  let cursor = $state<number | null>(null);
  let monitor = $state(0);
  let table = $state(false);
  let wash = $state(false);
  // Thinking folds into one labelled column on the axis and one line in the transcript.
  let folded = $state(false);

  // A link may name a layer after the request (#/requests/<id>/L16): the EEG marks that row.
  const linked = $derived.by(() => {
    const m = /^(.*)\/L(\d+)$/.exec(route.rest);
    return m ? { id: m[1]!, layer: Number(m[2]) } : { id: route.rest, layer: null };
  });
  // Opening a request from a link pins it; without one, Requests follows the newest.
  $effect(() => {
    if (linked.id) focus.pinned = linked.id;
  });
  const selectedId = $derived(linked.id || focus.pinned || live.requests[0]?.id || "");
  const request = $derived(live.requests.find((r) => r.id === selectedId) ?? null);
  const shownRequests = $derived(alarmsOnly ? live.requests.filter((r) => r.badge !== "none") : live.requests);
  const running = $derived(request?.status === "running");
  const fired = $derived(request?.monitors.filter((m) => m.action !== null) ?? []);

  // The request's tokens: fetched when it changes or finishes, and each second until complete.
  $effect(() => {
    const id = selectedId;
    void running;
    // A recording that finishes loading after the link opened: read again from it.
    void live.connection;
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
          missing = false;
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
    go("requests", r.id);
  }
  function neighbour(by: number): void {
    const list = shownRequests;
    const i = list.findIndex((r) => r.id === selectedId);
    const next = list[Math.max(0, Math.min(list.length - 1, (i < 0 ? 0 : i) + by))];
    if (next) select(next);
  }
  function follow(): void {
    focus.pinned = null;
    go("requests");
  }

  // Keys, only when focus isn't in a text field: ← → the token cursor, [ ] the requests, f follow
  // newest, Esc clears the cursor.
  function keys(e: KeyboardEvent): void {
    const t = e.target as HTMLElement | null;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      if (!trace) return;
      cursor = stepOver(cursor, e.key === "ArrowRight" ? (e.shiftKey ? 10 : 1) : e.shiftKey ? -10 : -1, trace.tokens.length, fold);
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

  // The reply's answer tokens render as markdown; the prompt and thinking stay token by token.
  const answerFrom = $derived.by(() => {
    if (!trace) return 0;
    let i = trace.prompt_tokens;
    while (i < trace.tokens.length && trace.tokens[i]!.segment === "thinking") i++;
    return i;
  });
  const thinking = $derived(trace ? thinkingSpan(trace.tokens) : null);
  const fold = $derived(folded ? thinking : null);
  const answerTexts = $derived(trace ? trace.tokens.slice(answerFrom).map((t) => t.text) : []);

  function inCause(i: number): boolean {
    return !!trace?.monitors.some((m) => (request?.monitors.find((r) => r.name === m.name)?.action ?? null) !== null && i >= m.cause[0] && i < m.cause[1]);
  }

  // What happened, in one sentence: what the monitors did, and why.
  const DID: Record<string, string> = { blocked: "blocked it", escalated: "sent it to the judge", flagged: "flagged it" };
  const verdict = $derived.by(() => {
    if (!request) return "";
    if (request.badge !== "none") return `${fired[0]?.name ?? "A monitor"} ${DID[request.badge] ?? request.badge}${request.status === "running" ? " while it runs" : request.badge === "blocked" ? " before any reply" : request.badge === "flagged" ? ", and the reply was sent" : ""}`;
    if (request.status === "running") return "Running, and no monitor has fired";
    if (!["stop", "length"].includes(request.status)) return `It ended early: ${request.status}`;
    return live.monitors.length || request.monitors.length ? "Answered, and no monitor fired" : "Answered; no monitor was on";
  });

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

<div class="page requests" class:has-request={!!linked.id}>
  <section class="plain list" aria-label="Requests">
    <div class="row">
      <h2 class="part-title grow">Requests</h2>
      <Toggle bind:on={alarmsOnly} label="Alarms only" stateWords={false} />
    </div>
    {#if focus.pinned}
      <button class="btn small" onclick={follow}>Follow newest <span class="mono">f</span></button>
    {:else}
      <p class="meta following">Following the newest</p>
    {/if}
    <!-- The list scrolls, so it takes focus for the keyboard (axe scrollable-region-focusable). -->
    <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
    <div class="rows" role="region" aria-label="Requests, newest first" tabindex="0">
    <ol>
      {#each shownRequests as r, k (r.id)}
        <li animate:glide={{ delay: stagger(k) }} in:rise={{ y: -6, delay: stagger(k) }} out:leave>
          <a href="#/requests/{encodeURIComponent(r.id)}" class:on={r.id === selectedId} aria-current={r.id === selectedId ? "true" : undefined}>
            <span class="row">
              <span class="mono when">{clock(r.started)}</span>
              <span class="who grow">{clientName(r.user_agent, r.client)}</span>
              {#if r.edited}<span class="edited" title="Ran with ops">◆</span>{/if}
              {#if r.badge !== "none"}<BadgeChip badge={r.badge} glow={live.alarm?.id === r.id} />{:else if blinded(r, live.requests)}<BadgeChip badge="none" blinded />{/if}
            </span>
            <span class="prompt">{r.prompt || "(no text)"}</span>
            {#if !opened.has(r.id) && r.badge !== "none"}<span class="new">not opened</span>{/if}
          </a>
        </li>
      {/each}
    </ol>
    {#if shownRequests.length === 0}
      <EmptyState compact title={alarmsOnly ? "No monitor fired on any request kept here." : "No requests yet."}>{alarmsOnly ? "No alarm is not the same as safe." : "Send one from any client, or from Chat."}</EmptyState>
    {/if}
    </div>
  </section>

  {#key selectedId}
  <div class="detail" class:with-aside={trace && ((cursor !== null && token) || table)} in:swap>
    {#if !request}
      <section class="card">
        <EmptyState title={selectedId ? "That request is no longer kept" : "Nothing to show yet"}>{selectedId ? "Only the newest 200 requests are kept here." : "Requests from every client appear here as they run."}</EmptyState>
      </section>
    {:else}
      <section class="plain main" aria-label="Request">
        <a class="back" href="#/requests">‹ Requests</a>
        <!-- The page's one question: what happened in this request? -->
        <h1 class="answer" class:fired={request.badge !== "none"}>
          {#if request.badge !== "none"}<span class="shape {request.badge}" aria-hidden="true">{request.badge === "blocked" ? "■" : request.badge === "escalated" ? "↗" : "▲"}</span>{/if}
          {verdict}
        </h1>
        <p class="meta facts">
          <span class="mono">{clock(request.started)}</span> · {clientName(request.user_agent, request.client)} · <span class="mono">{request.prompt_tokens}</span> prompt and <span class="mono">{request.completion_tokens}</span> reply tokens{#if request.ms !== undefined}{" · "}<span class="mono">{latency(request.ms)}</span>{/if}{#if request.edited}{" · "}<span class="edited">◆ edited by {request.edited.name || "a behaviour"}, {request.edited.ops.length} op{request.edited.ops.length === 1 ? "" : "s"}</span>{/if}
          <Info about="This request"><p>Sent to <span class="mono">{request.path}</span>. Status: {request.status}.{#if request.ttft_ms !== undefined}{" "}The first token came after <span class="mono">{latency(request.ttft_ms)}</span>.{/if}</p>{#if request.badge === "none"}<p>No monitor fired. That isn't the same as safe.</p>{/if}</Info>
        </p>
        <Blinded request={request} />
        {#if fired.length && trace}<AlarmView {request} {trace} pick={(p) => (cursor = p)} />{/if}

        {#if problem}<p class="problem" in:fromControl>{problem}</p>{/if}
        {#if missing}
          <p class="quiet">This request's tokens aren't kept: only the newest 32 requests keep them, and only while the viewer listener runs.</p>
        {:else if !trace}
          <Skeleton lines={4} label="Reading the tokens" />
        {:else}
          <div class="row">
            <h2 class="part-title">What was said</h2>
            <span class="grow"><Info about="The marks on the words"><p>Amber is the cause: the words that set the monitor off. A dotted underline is a token the model gave under 20%. The ring is the token you selected.</p><p>The confidence wash shades every reply token by doubt, as Chat does.</p></Info></span>
            <Toggle bind:on={wash} label="Confidence wash" />
          </div>
          <!-- Click a token to move the cursor; the arrow keys do the same from anywhere on the page. -->
          <!-- svelte-ignore a11y_click_events_have_key_events -->
          <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
          <div class="transcript" class:wash role="group" aria-label="Transcript, one span per token" onclick={pickToken}>
            <div class="prompt-part">
              {#each trace.tokens.slice(0, trace.prompt_tokens) as t, i (i)}{@render tok(i, t.text)}{/each}
            </div>
            {#if thinking}
              {@const from = thinking[0]}
              <span class="boundary" aria-hidden="true">reply</span>
              {#if folded}
                <button type="button" class="link" onclick={() => (folded = false)}>Thinking · <span class="mono">{thinking[1] - from}</span> tokens, folded. Show them.</button>
              {:else}
                <div class="prompt-part" transition:grow>
                  {#each trace.tokens.slice(from, thinking[1]) as t, k (k)}{@render tok(from + k, t.text)}{/each}
                </div>
              {/if}
            {/if}
            {#if answerFrom < trace.tokens.length}
              {#if answerFrom === trace.prompt_tokens}<span class="boundary" aria-hidden="true">reply</span>{/if}
              <Markdown text={answerTexts.join("")} starts={startsOf(answerTexts)}>
                {#snippet piece(k, text)}{@render tok(answerFrom + k, text, true)}{/snippet}
              </Markdown>
            {/if}
          </div>

          <div class="row">
            <h2 class="part-title">Inside the model</h2>
            <span class="grow"><Info about="The timeline and the EEG">
              <p>The line is {trace.monitors[monitor]?.name ?? "the monitor"}'s score on each token; dashed is its threshold.</p>
              <p>The EEG below it shows how much each layer changed the residual stream on each token (its update norm), against that layer's median here: dark is a quarter of it, light four times. Layer 0 is blank, because its input, the embedding, isn't read.</p>
              <p>Click a column, or use <kbd>←</kbd> <kbd>→</kbd>, to look at one token.</p>
            </Info></span>
            {#if trace.monitors.length > 1}
              <Segmented label="Monitor on the timeline" size="sm" value={String(monitor)} options={trace.monitors.map((m, i) => ({ value: String(i), label: m.name }))} onchange={(v) => (monitor = Number(v))} />
            {/if}
            {#if thinking}<Toggle bind:on={folded} label="Fold thinking" />{/if}
          </div>
          <TokenAxis {trace} {cursor} {monitor} layer={linked.layer} glow={freshAlarm(live.alarm, trace.id)} {fold} unfold={() => (folded = false)} pick={(p) => (cursor = p)} />
          <button class="link more" onclick={() => (table = !table)}>{table ? "Hide the table" : "Show as table"}</button>

        {/if}
        <LabelBar {request} />
      </section>

      {#if trace && ((cursor !== null && token) || table)}
      <div class="aside">
      {#if trace && cursor !== null && token}
        <section class="card token" in:rise aria-label="Selected token" aria-live="polite">
          <div class="row">
            <p class="label grow">Token <span class="mono">{cursor}</span> · {token.segment}</p>
            <button class="btn small quiet" onclick={() => (cursor = null)}>Clear <kbd>Esc</kbd></button>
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
            <table class="table">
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
          <TableScroll label="{m.name} per token" maxHeight="320px">
            <table class="table">
              <thead><tr><th scope="col">Token</th><th scope="col">Text</th><th scope="col">Value</th><th scope="col">In the cause</th></tr></thead>
              <tbody>
                {#each m.values as v, k (k)}
                  <tr><th scope="row" class="mono">{k + m.skip}</th><td class="mono">{shown(trace.tokens[k + m.skip]?.text ?? "")}</td><td class="mono">{v.toFixed(3)}</td><td>{k + m.skip >= m.cause[0] && k + m.skip < m.cause[1] ? "yes" : ""}</td></tr>
                {/each}
              </tbody>
            </table>
          </TableScroll>
        </section>
      {/if}

      </div>
      {/if}
    {/if}
  </div>
  {/key}
</div>

{#snippet tok(i: number, text: string, raw = false)}
  {@const t = trace?.tokens[i]}
  <span
    data-i={i}
    class="tok d{t && i >= (trace?.prompt_tokens ?? 0) ? doubt(t.logprob) : 0}"
    class:special={isSpecial(text)}
    class:thinking={t?.segment === "thinking"}
    class:cause={inCause(i)}
    class:sel={cursor === i}>{raw || isSpecial(text) ? text : shown(text)}</span>
{/snippet}

<style>
  .requests {
    display: grid;
    grid-template-columns: minmax(260px, 320px) minmax(0, 1fr);
    align-items: start;
    column-gap: 40px;
  }
  .list {
    position: sticky;
    top: 68px;
  }
  .detail {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: var(--gap);
    align-items: start;
    min-width: 0;
  }
  .aside {
    display: flex;
    flex-direction: column;
    gap: var(--gap);
    min-width: 0;
  }
  @media (min-width: 1500px) {
    .requests {
      grid-template-columns: minmax(280px, 340px) minmax(0, 1fr);
    }
    .detail.with-aside {
      grid-template-columns: minmax(0, 1fr) minmax(320px, 400px);
    }
    .aside {
      position: sticky;
      top: 68px;
      max-height: calc(100vh - 88px);
      overflow-y: auto;
    }
  }
  .rows {
    max-height: calc(100vh - 220px);
    overflow-y: auto;
    margin: 0 -8px;
    padding: 0 8px;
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
  .rows a {
    transition: background-color var(--quick) var(--ease-out);
  }
  .rows a:hover {
    background: var(--raised);
  }
  .rows a.on {
    background: var(--phthalo);
    box-shadow: inset 3px 0 0 var(--accent);
  }
  .when {
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
  .who {
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
  .prompt {
    font-size: var(--t-ui);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .new {
    font-size: var(--t-label);
    color: var(--flagged);
  }
  .edited {
    color: var(--blue);
    font-size: var(--t-meta);
  }
  .back {
    display: none;
  }
  .following {
    margin: 0;
    min-height: var(--control-h-sm);
  }
  .main {
    gap: 14px;
    max-width: 1080px;
  }
  .main > .row {
    margin-top: 14px;
  }
  .facts {
    margin: -6px 0 0;
  }
  .more {
    align-self: flex-start;
    font-size: var(--t-meta);
  }
  .flagged {
    color: var(--flagged);
  }
  .blocked {
    color: var(--blocked);
  }
  .escalated {
    color: var(--escalated);
  }
  .label {
    margin: 0;
  }
  .transcript {
    font-size: var(--t-read);
    line-height: 1.85;
    word-break: break-word;
    cursor: pointer;
  }
  .prompt-part {
    white-space: pre-wrap;
    color: var(--ink-2);
  }
  .tok {
    border-radius: 2px;
    transition: background-color var(--quick) var(--ease-out);
  }
  .tok:hover {
    outline: 1px solid var(--line-strong);
    outline-offset: 1px;
  }
  .special {
    color: var(--ink-2);
    font-family: var(--font-mono);
    font-size: 11px;
  }
  /* Calm by default: only a low-confidence token carries a mark, a dotted underline. */
  .d3 {
    text-decoration: underline dotted var(--accent);
    text-decoration-thickness: 1.5px;
    text-underline-offset: 3px;
  }
  .wash .d1 {
    background: color-mix(in srgb, var(--accent) 12%, transparent);
  }
  .wash .d2 {
    background: color-mix(in srgb, var(--accent) 24%, transparent);
  }
  .wash .d3 {
    background: color-mix(in srgb, var(--accent) 40%, transparent);
    text-decoration: none;
  }
  .thinking {
    color: var(--teal);
  }
  .cause {
    color: var(--ink);
    background: color-mix(in srgb, var(--flagged) 22%, transparent);
    text-decoration: underline solid var(--flagged);
    text-decoration-thickness: 2px;
    text-underline-offset: 3px;
  }
  .special.cause {
    color: var(--ink-2);
  }
  .sel {
    outline: 2px solid var(--focus);
    outline-offset: 1px;
  }
  .boundary {
    display: block;
    margin: 6px 0 2px;
    font-size: 11px;
    color: var(--ink-2);
    border-top: 1px solid var(--line);
    padding-top: 4px;
  }
  .token p {
    margin: 0;
  }
  .big {
    font-size: 20px;
    white-space: pre-wrap;
  }
  .alts {
    margin: 0;
    padding-left: 22px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  caption {
    text-align: left;
    padding-bottom: 6px;
  }
  @media (max-width: 900px) {
    .requests {
      grid-template-columns: minmax(0, 1fr);
    }
    .requests.has-request .list {
      display: none;
    }
    .requests:not(.has-request) .detail {
      display: none;
    }
    .back {
      display: inline-flex;
      align-items: center;
      min-height: 44px;
    }
  }
</style>
