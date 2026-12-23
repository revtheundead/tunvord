<script lang="ts">
  import { freshAlarm } from "../lib/live.svelte";
  import Swap from "./ui/Swap.svelte";
  import { chat, focus, go, live, opened, playground, TOUR_EMAIL, tour } from "../lib/app.svelte";
  import { bytes, clientName, clock, duration, latency, MISSING, rate, splitCause } from "../lib/format";
  import type { RequestInfo } from "../lib/types";
  import { fetchTrace, type Trace } from "../lib/trace";
  import BadgeChip from "./BadgeChip.svelte";
  import Blinded from "./Blinded.svelte";
  import { blinded } from "../lib/monitors";
  import TokenAxis from "./TokenAxis.svelte";
  import Markdown from "./Markdown.svelte";
  import Button from "./ui/Button.svelte";
  import EmptyState from "./ui/EmptyState.svelte";
  import { depart, glide, leave, rise, stagger } from "../lib/motion";

  const s = $derived(live.system);
  const engine = $derived(live.engine);
  const latest = $derived(live.requests[0]);
  const parts = $derived(latest ? splitCause(latest.prompt, cause(latest)) : ["", "", ""]);
  const lastReply = $derived(live.requests.find((r) => r.decode_tokens_per_s !== undefined));
  const hour = $derived(s?.last_hour);
  const alarms = $derived(live.requests.filter((r) => r.badge !== "none" && !opened.has(r.id)));
  const recent = $derived(live.requests.slice(0, 5));
  const monitorsOn = $derived(live.monitors.length);
  const uncalibrated = $derived(live.monitors.filter((m) => !m.calibrated));
  const playgroundOn = $derived(playground.ops.filter((o) => o.on).length);
  const chatOps = $derived(chat.ops(playground).length);
  const firstRun = $derived(live.connection === "live" && live.requests.length === 0);
  const apiPort = $derived(location.port === "8081" ? "8080" : "<API port>");

  // The monitor whose cause to mark: the first that acted.
  function cause(r: RequestInfo): string | undefined {
    return r.monitors.find((m) => m.action !== null && m.cause_text)?.cause_text;
  }
  function detail(r: RequestInfo): string {
    const m = r.monitors.find((x) => x.action !== null);
    return m && m.score !== null ? `${m.name} ${m.score.toFixed(2)}` : "";
  }
  function open(r: RequestInfo): void {
    opened.add(r.id);
    focus.pinned = r.id;
    go("requests", r.id);
  }

  function startTour(): void {
    tour.step = 1;
    go("chat", TOUR_EMAIL);
  }

  // The latest request's tokens, for the small timeline and EEG: fetched when it changes, and
  // each second until the engine has them all.
  let mini = $state<Trace | null>(null);
  $effect(() => {
    const id = latest?.id;
    void latest?.status;
    if (!id) return;
    let stop = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = async () => {
      try {
        const t = await fetchTrace(id);
        if (stop) return;
        mini = t;
        if (t && !t.complete) timer = setTimeout(load, 1000);
      } catch {
        // The engine may have dropped its tokens; the request still links to its page.
      }
    };
    void load();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  });

  let ask = $state("");
  function submit(e: SubmitEvent): void {
    e.preventDefault();
    if (!ask.trim()) return;
    depart(document.getElementById("ask"));
    go("chat", ask.trim());
  }
</script>

<div class="page overview">
  {#if live.connection === "unauthorised" || live.connection === "incompatible"}
    <section class="card notice" role="alert">
      <p class="label">Not connected</p>
      <p>{live.problem}</p>
    </section>
  {/if}

  {#if firstRun}
    <section class="card first fade-in" aria-label="Getting started">
      <h1 class="hero">See inside the model while it answers.</h1>
      <p class="lede">
        tunvord serves {engine?.model ?? "the model"} over an OpenAI-compatible API, and this page shows every request as it runs: what the monitors decided,
        and why.
      </p>
      <ol class="steps">
        <li><b>Ask.</b> The tour sends a made-up email with a hidden instruction in it. Watch what the monitors make of it.</li>
        <li><b>Look inside.</b> See which words set off an alarm, and the activity of every layer on each word.</li>
        <li><b>Steer.</b> Push the model towards "ocean" with one slider, and compare the reply with the unedited one.</li>
      </ol>
      <div class="row">
        <Button variant="primary" onclick={startTour}>Take the 30-second tour</Button>
        <Button href="#/chat">Just chat</Button>
        <span class="quiet">The tour can be reopened from Overview at any time.</span>
      </div>
      <p class="label">Connect a client</p>
      <pre class="mono">curl http://127.0.0.1:{apiPort}/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"{"}"messages": [{"{"}"role": "user", "content": "Hello"{"}"}]{"}"}'</pre>
      <p class="quiet">
        {#if monitorsOn > 0}<span class="mono">{monitorsOn}</span> monitor{monitorsOn === 1 ? "" : "s"} on.{:else}No monitors on: start the engine with <code class="mono">--monitors</code> to watch requests.{/if} {chatOps
          ? `◆ ${playground.name} is on for Chat.`
          : "No ops on."} To open this page on a phone, start the engine with <code class="mono">--observe-listen 0.0.0.0:8081</code> and scan the code it prints.
      </p>
    </section>
  {/if}

  <section class="tiles" aria-label="Status">
    <div class="tile">
      <p class="label">Engine</p>
      <div class="big">
        {#if lastReply}
          <Swap class="mono bignum" value={rate(lastReply.decode_tokens_per_s)} /><span class="unit"><span class="mono">tok/s</span> decode, last reply</span>
        {:else}
          <span class="bignum">{MISSING}</span><span class="unit">decode speed after the first reply</span>
        {/if}
      </div>
      <span class="sub">
        {#if s}Live for <span class="mono">{duration(s.uptime_s)}</span>{:else}Waiting for the first sample{/if} · <span class="mono">{bytes(s?.resident_memory_bytes)}</span> memory
      </span>
      <span class="sub">
        {#if s?.cpu_temperature_celsius !== undefined}<span class="mono">{Math.round(s.cpu_temperature_celsius)} °C</span>, {s.cpu_throttled ? "throttled" : "not throttled"}{:else}Temperature not readable here{/if}
      </span>
    </div>
    <a class="tile" href="#/monitors">
      <p class="label">Monitors</p>
      {#if monitorsOn > 0}
        <div class="big">
          <Swap class="mono bignum" value={monitorsOn} /><span class="unit">on</span>
          {#if uncalibrated.length === 0}<span class="ok">✓ all calibrated</span>{/if}
        </div>
        {#each uncalibrated as m (m.name)}<span class="sub uncal"><span class="shape">◇</span> {m.name} uncalibrated</span>{/each}
      {:else}
        <div class="big"><span class="bignum words">No monitors on</span></div>
        <span class="sub">Start the engine with --monitors to watch every request.</span>
      {/if}
      <span class="go">Monitors ›</span>
    </a>
    <a class="tile" href="#/playground">
      <p class="label">Ops</p>
      {#if chatOps > 0}
        <div class="big"><span class="bignum words edited">◆ {playground.name}</span><span class="unit"><span class="mono"><Swap value={chatOps} /></span> op{chatOps === 1 ? "" : "s"} on</span></div>
        <span class="sub">Chat's replies are edited by these ops. API clients send their own.</span>
      {:else}
        <div class="big"><span class="bignum words">No ops on Chat</span></div>
        <span class="sub">Chat's replies are unedited. Ops from the Playground apply to Chat only; API clients send their own.</span>
      {/if}
      {#if playgroundOn > chatOps}<span class="sub">The Playground compares <span class="mono">{playgroundOn}</span> op{playgroundOn === 1 ? "" : "s"} on its own prompt.</span>{/if}
      <span class="go">Playground ›</span>
    </a>
    <a class="tile" href="#/requests">
      <p class="label">Last hour</p>
      <div class="big">
        <Swap class="mono bignum" value={hour?.requests ?? MISSING} /><span class="unit">requests from <span class="mono"><Swap value={hour?.clients ?? MISSING} /></span> client{hour?.clients === 1 ? "" : "s"}</span>
      </div>
      <span class="sub counts">
        <span class:flagged={(hour?.flagged ?? 0) > 0}><span class="shape">▲</span> <span class="mono">{hour?.flagged ?? 0}</span> flagged</span> ·
        <span class:blocked={(hour?.blocked ?? 0) > 0}><span class="shape">■</span> <span class="mono">{hour?.blocked ?? 0}</span> blocked</span> ·
        <span class:escalated={(hour?.escalated ?? 0) > 0}><span class="shape">↗</span> <span class="mono">{hour?.escalated ?? 0}</span> escalated</span>
      </span>
      <span class="go">Requests ›</span>
    </a>
  </section>

  <div class="main">
    {#if latest}
      <section class="card latest" aria-label="Latest request">
        <div class="row">
          <p class="label grow">Latest request · following newest</p>
          <span class="meta"><span class="mono">{clock(latest.started)}</span> · {clientName(latest.user_agent, latest.client)} · <span class="mono">{latest.prompt_tokens + latest.completion_tokens} tokens</span></span>
          {#if latest.status === "running" && latest.read_at === undefined && live.monitors.length > 0}
            <span class="meta">monitors reading…</span>
          {:else}
            {#key latest.id + latest.badge}<span class="fade-in"><BadgeChip badge={latest.badge} glow={live.alarm?.id === latest.id} detail={detail(latest)} reply blinded={blinded(latest, live.requests) !== null} /></span>{/key}
          {/if}
        </div>
        {#key latest.id}
          <div class="latest-body" in:rise>
            <p class="prompt">{parts[0]}{#if parts[1]}<mark>{parts[1]}</mark>{/if}{parts[2]}</p>
            <Blinded request={latest} />
            {#if latest.reply}
              <!-- A region that scrolls takes focus so it can be scrolled from the keyboard (axe scrollable-region-focusable). -->
              <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
              <div class="reply" role="region" aria-label="Reply" tabindex="0">
                <span class="label">Reply</span>
                <Markdown text={latest.reply} compact />
                {#if latest.status === "running"}<span class="running">…</span>{/if}
              </div>
            {:else if latest.status === "blocked"}
              <p class="reply quiet">No reply was sent: a monitor blocked it.</p>
            {/if}
          </div>
        {/key}
        {#if mini && mini.id === latest.id && mini.tokens.length > 1}
          <p class="label">Timeline · {mini.monitors[0]?.name ?? "no monitor"} score per token &nbsp;·&nbsp; EEG · how much each layer changed on each token</p>
          <TokenAxis trace={mini} cursor={null} monitor={0} glow={freshAlarm(live.alarm, mini.id)} pick={() => open(latest)} compact />
        {/if}
        <div class="row">
          {#if latest.badge !== "none"}<Button variant="primary" onclick={() => open(latest)}>Why did it fire?</Button>{/if}
          <Button onclick={() => open(latest)}>Open request</Button>
          <span class="meta push">
            {#if latest.status === "running"}running{:else}{latest.status} · <span class="mono">{latency(latest.ms)}</span>{/if}{#if latest.ttft_ms !== undefined}{" · first token "}<span
                class="mono">{latency(latest.ttft_ms)}</span>{/if}
          </span>
        </div>
      </section>
    {/if}

    <div class="side">
      {#if latest}
        <section class="card" aria-label="Needs a look">
          <div class="row"><p class="label grow">Needs a look</p><span class="meta"><span class="mono">{alarms.length}</span> not yet opened</span></div>
          {#if alarms.length}
            <ul class="nls">
              {#each alarms.slice(0, 6) as r, i (r.id)}
                {@const m = r.monitors.find((x) => x.action !== null)}
                <li animate:glide={{ delay: stagger(i) }} in:rise={{ y: -8, delay: stagger(i) }} out:leave>
                  <button class="nl" onclick={() => open(r)}>
                    <span class="shape {r.badge}" aria-hidden="true">{r.badge === "blocked" ? "■" : r.badge === "escalated" ? "↗" : "▲"}</span>
                    <span class="nl-what"><b>{m?.name ?? "a monitor"}</b> {r.badge}<span class="meta"><span class="mono">{clock(r.started)}</span> · {clientName(r.user_agent, r.client)}</span></span>
                    <span class="go">Open ›</span>
                  </button>
                </li>
              {/each}
            </ul>
          {:else}
            <EmptyState compact title="No monitor fired{live.monitors.length === 0 ? ': none are on' : ''}." />
          {/if}
          <p class="quiet">Alarms stay here until you open them. An empty list means no monitor fired, not that every request was safe.</p>
        </section>
      {/if}

      <form class="card ask" aria-label="Ask the model" onsubmit={submit}>
        <label for="ask" class="label">Ask the model</label>
        <div class="askrow">
          <input id="ask" class="input" bind:value={ask} placeholder="Opens Chat with your message" autocomplete="off" />
          <Button variant="primary" type="submit">Send</Button>
        </div>
        {#if chatOps}<span class="chip edited askops"><span class="shape" aria-hidden="true">◆</span> {playground.name} applies to this message</span>{/if}
      </form>
    </div>
  </div>

  <section class="ways" aria-label="Start something">
    <a class="tile way" href="#/chat"><p class="label">Chat</p><b>See where the model hesitated</b><span class="sub">Every reply is tinted by confidence. Click a word for the alternatives it nearly chose.</span><span class="go">Open Chat ›</span></a>
    <a class="tile way steer" href="#/playground"><p class="label">Playground</p><b>Steer it towards a concept</b><span class="sub">Starts with "ocean" at its model default. Drag the slider and watch the reply change, beside the unedited one.</span><span class="go">Try steering ›</span></a>
    <a class="tile way" href="#/monitors"><p class="label">Monitors</p><b>See what is watching</b><span class="sub">Each monitor's calibration, its live scores, its alarms and what it is known to miss.</span><span class="go">Open Monitors ›</span></a>
  </section>
  {#if !firstRun && live.connection !== "replay"}<p class="quiet tourline">New here? <button class="link" onclick={startTour}>Take the 30-second tour</button>.</p>{/if}

  <div class="lower">
    {#if recent.length > 0}
      <section class="card" aria-label="Recent requests">
        <div class="row"><p class="label grow">Recent requests · all clients</p><a href="#/requests">All requests ›</a></div>
        <!-- A region that scrolls takes focus so it can be scrolled from the keyboard (axe scrollable-region-focusable). -->
        <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
        <div class="scroll" role="region" aria-label="Recent requests" tabindex="0">
          <table class="table">
            <thead><tr><th>Time</th><th>Client</th><th>Prompt</th><th class="num">In / out</th><th>Monitors</th><th class="num">Latency</th><th>Ops</th></tr></thead>
            <tbody>
              {#each recent as r, i (r.id)}
                <tr animate:glide={{ delay: stagger(i) }} class="newrow">
                  <td class="mono">{clock(r.started)}</td>
                  <td>{clientName(r.user_agent, r.client)}</td>
                  <td class="p"><a href="#/requests/{encodeURIComponent(r.id)}">{r.prompt || "(no text)"}</a></td>
                  <td class="num">{r.prompt_tokens} / {r.completion_tokens}</td>
                  <td>{#if r.read_at !== undefined || r.status !== "running"}<BadgeChip badge={r.badge} glow={live.alarm?.id === r.id} blinded={blinded(r, live.requests) !== null} />{:else}<span class="quiet">reading…</span>{/if}</td>
                  {#if r.status === "running"}<td class="num">running</td>{:else}<td class="num">{latency(r.ms)}</td>{/if}
                  <td>{#if r.edited}<span class="edited"><span class="shape" aria-hidden="true">◆</span> <span class="mono">{r.edited.ops.length}</span> op{r.edited.ops.length === 1 ? "" : "s"}</span>{:else}<span class="quiet">none</span>{/if}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </section>
    {/if}

    <section class="card clients" aria-label="Connected clients">
      <p class="label">Connected</p>
      <ul class="clist">
        {#each live.clients.viewers as v, i (v.since + v.address + i)}<li><span class="ctype">viewer</span> {clientName(v.user_agent, v.address)}</li>{/each}
        {#each live.clients.api as c (c.address + c.user_agent)}<li><span class="ctype">API</span> {clientName(c.user_agent, c.address)} <span class="meta"><span class="mono">{c.requests}</span> request{c.requests === 1 ? "" : "s"} in the last hour</span></li>{/each}
        {#if live.clients.viewers.length + live.clients.api.length === 0}<li class="quiet">No clients connected.</li>{/if}
      </ul>
      <p class="quiet">Anyone who can open this page sees every request's prompts and replies, from every client.</p>
    </section>
  </div>
</div>

<style>
  .overview {
    gap: var(--gap);
  }
  .hero {
    font-size: var(--t-hero);
    line-height: 1.2;
    font-weight: 600;
    letter-spacing: -0.01em;
    margin: 0;
  }
  .tourline {
    margin-top: -8px;
  }
  .askops {
    align-self: flex-start;
  }
  .lede {
    font-size: var(--t-read);
    line-height: var(--lh-read);
    margin: 0;
    color: var(--ink-2);
    max-width: 70ch;
  }
  .steps {
    margin: 0;
    padding-left: 20px;
    display: grid;
    gap: 6px;
    font-size: var(--t-body);
  }
  pre {
    margin: 0;
    padding: 12px 14px;
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: var(--radius-control);
    font-size: var(--t-meta);
    overflow-x: auto;
  }
  .label {
    margin: 0;
  }
  .tiles {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
  }
  .tile {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-panel);
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    text-decoration: none;
    color: var(--ink);
    min-width: 0;
    transition:
      border-color var(--quick) var(--ease-out),
      transform var(--quick) var(--ease-out);
  }
  a.tile:hover {
    border-color: var(--line-strong);
    color: var(--ink);
  }
  a.tile:hover .go {
    color: var(--focus);
  }
  .big {
    display: flex;
    align-items: baseline;
    gap: 8px;
    flex-wrap: wrap;
  }
  .big :global(.bignum) {
    font-size: 24px;
    line-height: 30px;
  }
  .bignum.words {
    font-size: 18px;
    font-weight: 500;
  }
  .unit,
  .sub {
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
  .ok {
    font-size: var(--t-meta);
    color: var(--accent);
  }
  .uncal {
    color: var(--blue);
  }
  .edited {
    color: var(--blue);
  }
  .go {
    margin-top: auto;
    padding-top: 4px;
    font-size: var(--t-meta);
    color: var(--accent);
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
  .notice {
    border-color: var(--line-strong);
  }
  .main {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(320px, 400px);
    gap: var(--gap);
    align-items: start;
  }
  .main > .side:only-child {
    grid-column: 1 / -1;
  }
  .side {
    display: flex;
    flex-direction: column;
    gap: var(--gap);
    min-width: 0;
  }
  .latest-body {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .push {
    margin-left: auto;
  }
  .prompt {
    margin: 0;
    font-size: var(--t-body);
    line-height: 1.6;
    color: var(--ink-2);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    max-height: 9.6em;
    overflow-y: auto;
  }
  mark {
    color: var(--ink);
    background: color-mix(in srgb, var(--flagged) 18%, transparent);
    box-shadow: inset 0 -2px 0 var(--flagged);
  }
  .reply {
    margin: 0;
    max-height: 16em;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: 10px 12px;
    border-radius: var(--radius-control);
    background: var(--bg);
    border: 1px solid var(--line);
  }
  .running {
    color: var(--ink-2);
  }
  .nls {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  .nl {
    all: unset;
    box-sizing: border-box;
    width: 100%;
    display: grid;
    grid-template-columns: auto 1fr auto;
    gap: 4px 12px;
    align-items: center;
    padding: 10px 8px;
    margin: 0 -8px;
    border-radius: var(--radius-control);
    font-size: var(--t-ui);
    cursor: pointer;
    transition: background-color var(--quick) var(--ease-out);
  }
  .nl:hover {
    background: var(--raised);
  }
  .nls li + li .nl {
    border-top: 1px solid var(--line);
    border-radius: 0;
  }
  .nl-what {
    display: flex;
    flex-direction: column;
  }
  .nl:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .ask {
    gap: 8px;
  }
  .askrow {
    display: flex;
    gap: 8px;
  }
  .askrow input {
    flex: 1;
    font-size: var(--t-body);
    min-height: 36px;
  }
  .ways {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
  }
  .way {
    padding: 18px 20px;
  }
  .way b {
    font-size: var(--t-read);
    font-weight: 600;
  }
  .way .sub {
    font-size: var(--t-ui);
    line-height: 1.5;
  }
  .steer {
    border-color: color-mix(in srgb, var(--accent) 45%, var(--line));
  }
  .lower {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(320px, 400px);
    gap: var(--gap);
    align-items: start;
  }
  .lower > :only-child {
    grid-column: 1 / -1;
  }
  .scroll {
    overflow-x: auto;
  }
  td {
    white-space: nowrap;
  }
  td.p {
    white-space: normal;
    max-width: 0;
    width: 40%;
  }
  td.p a {
    display: block;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    color: var(--ink);
    text-decoration: none;
  }
  td.p a:hover {
    color: var(--accent);
    text-decoration: underline;
  }
  .newrow {
    animation: row-wash var(--slow) linear;
  }
  @keyframes row-wash {
    from {
      background: var(--phthalo);
    }
  }
  .clist {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-size: var(--t-ui);
  }
  .clist li {
    display: grid;
    grid-template-columns: 56px minmax(0, 1fr);
    column-gap: 4px;
  }
  .clist li .meta {
    grid-column: 2;
  }
  .clist li.quiet {
    display: block;
  }
  .ctype {
    padding-top: 2px;
    font-size: var(--t-label);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--ink-2);
  }
  @media (min-width: 1600px) {
    .main,
    .lower {
      grid-template-columns: minmax(0, 1fr) minmax(360px, 460px);
    }
  }
  @media (max-width: 1100px) {
    .tiles {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .main,
    .lower,
    .ways {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  @media (max-width: 560px) {
    .tiles {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  @media (prefers-reduced-motion: reduce) {
    .newrow {
      animation: none;
    }
  }
</style>
