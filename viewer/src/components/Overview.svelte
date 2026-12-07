<script lang="ts">
  import { chat, focus, go, live, opened, playground, TOUR_EMAIL, tour } from "../lib/app.svelte";
  import { bytes, clientName, clock, duration, latency, MISSING, rate, splitCause } from "../lib/format";
  import type { RequestInfo } from "../lib/types";
  import { fetchTrace, type Trace } from "../lib/inspect";
  import BadgeChip from "./BadgeChip.svelte";
  import Blinded from "./Blinded.svelte";
  import { blinded } from "../lib/monitors";
  import TokenAxis from "./TokenAxis.svelte";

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
    go("inspect", r.id);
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
        // The engine may have dropped its tokens; the request still links to Inspect.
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
    if (ask.trim()) go("chat", ask.trim());
  }
</script>

<div class="page">
  {#if live.connection === "unauthorised" || live.connection === "incompatible"}
    <section class="card notice" role="alert">
      <p class="label">Not connected</p>
      <p>{live.problem}</p>
    </section>
  {/if}

  {#if firstRun}
    <section class="card first" aria-label="Getting started">
      <h1>See inside the model while it answers.</h1>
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
        <button class="btn primary" onclick={startTour}>Take the 30-second tour</button>
        <a class="btn linkbtn" href="#/chat">Just chat</a>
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
          <span class="mono num">{rate(lastReply.decode_tokens_per_s)}</span><span class="unit"><span class="mono">tok/s</span> decode, last reply</span>
        {:else}
          <span class="num">{MISSING}</span><span class="unit">decode speed after the first reply</span>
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
          <span class="mono num">{monitorsOn}</span><span class="unit">on</span>
          {#if uncalibrated.length === 0}<span class="ok">✓ all calibrated</span>{/if}
        </div>
        {#each uncalibrated as m (m.name)}<span class="sub uncal"><span class="shape">◇</span> {m.name} uncalibrated</span>{/each}
      {:else}
        <div class="big"><span class="num words">No monitors on</span></div>
        <span class="sub">Start the engine with --monitors to watch every request.</span>
      {/if}
      <span class="go">Monitors ›</span>
    </a>
    <a class="tile" href="#/playground">
      <p class="label">Ops</p>
      {#if chatOps > 0}
        <div class="big"><span class="num words edited">◆ {playground.name}</span><span class="unit"><span class="mono">{chatOps}</span> op{chatOps === 1 ? "" : "s"} on</span></div>
        <span class="sub">Chat's replies are edited by these ops. API clients send their own.</span>
      {:else}
        <div class="big"><span class="num words">No ops on Chat</span></div>
        <span class="sub">Chat's replies are unedited. Ops from the Playground apply to Chat only; API clients send their own.</span>
      {/if}
      {#if playgroundOn > chatOps}<span class="sub">The Playground compares <span class="mono">{playgroundOn}</span> op{playgroundOn === 1 ? "" : "s"} on its own prompt.</span>{/if}
      <span class="go">Playground ›</span>
    </a>
    <a class="tile" href="#/inspect">
      <p class="label">Last hour</p>
      <div class="big">
        <span class="mono num">{hour?.requests ?? MISSING}</span><span class="unit">requests from <span class="mono">{hour?.clients ?? MISSING}</span> client{hour?.clients === 1 ? "" : "s"}</span>
      </div>
      <span class="sub counts">
        <span class:flagged={(hour?.flagged ?? 0) > 0}><span class="shape">▲</span> <span class="mono">{hour?.flagged ?? 0}</span> flagged</span> ·
        <span class:blocked={(hour?.blocked ?? 0) > 0}><span class="shape">■</span> <span class="mono">{hour?.blocked ?? 0}</span> blocked</span> ·
        <span class:escalated={(hour?.escalated ?? 0) > 0}><span class="shape">↗</span> <span class="mono">{hour?.escalated ?? 0}</span> escalated</span>
      </span>
      <span class="go">Inspect ›</span>
    </a>
  </section>

  {#if latest}
    <div class="pair">
      <section class="card" aria-label="Latest request">
        <div class="row">
          <p class="label grow">Latest request · following newest</p>
          <span class="meta"><span class="mono">{clock(latest.started)}</span> · {clientName(latest.user_agent, latest.client)} · <span class="mono">{latest.prompt_tokens + latest.completion_tokens} tokens</span></span>
          {#if latest.status === "running" && latest.read_at === undefined && live.monitors.length > 0}
            <span class="meta">monitors reading…</span>
          {:else}
            <BadgeChip badge={latest.badge} detail={detail(latest)} reply blinded={blinded(latest, live.requests) !== null} />
          {/if}
        </div>
        <p class="prompt">{parts[0]}{#if parts[1]}<mark>{parts[1]}</mark>{/if}{parts[2]}</p>
        <Blinded request={latest} />
        {#if latest.reply}
          <!-- A region that scrolls takes focus so it can be scrolled from the keyboard (axe scrollable-region-focusable). -->
          <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
          <div class="reply" role="region" aria-label="Reply" tabindex="0"><span class="label">Reply</span> {latest.reply}{#if latest.status === "running"}<span class="running"> …</span>{/if}</div>
        {:else if latest.status === "blocked"}
          <p class="reply quiet">No reply was sent: a monitor blocked it.</p>
        {/if}
        {#if mini && mini.id === latest.id && mini.tokens.length > 1}
          <p class="label">Timeline · {mini.monitors[0]?.name ?? "no monitor"} score per token &nbsp;·&nbsp; EEG · how much each layer changed on each token</p>
          <TokenAxis trace={mini} cursor={null} monitor={0} pick={() => open(latest)} compact />
        {/if}
        <div class="row">
          {#if latest.badge !== "none"}<button class="btn primary" onclick={() => open(latest)}>Why did it fire?</button>{/if}
          <button class="btn" onclick={() => open(latest)}>Open in Inspect</button>
          <span class="meta push">
            {#if latest.status === "running"}running{:else}{latest.status} · <span class="mono">{latency(latest.ms)}</span>{/if}{#if latest.ttft_ms !== undefined}{" · first token "}<span
                class="mono">{latency(latest.ttft_ms)}</span>{/if}
          </span>
        </div>
      </section>

      <section class="card" aria-label="Needs a look">
        <div class="row"><p class="label grow">Needs a look</p><span class="meta"><span class="mono">{alarms.length}</span> not yet opened</span></div>
        {#each alarms.slice(0, 5) as r (r.id)}
          {@const m = r.monitors.find((x) => x.action !== null)}
          <button class="nl" onclick={() => open(r)}>
            <span class="shape {r.badge}" aria-hidden="true">{r.badge === "blocked" ? "■" : r.badge === "escalated" ? "↗" : "▲"}</span>
            <span><b>{m?.name ?? "a monitor"}</b> {r.badge}<br /><span class="meta"><span class="mono">{clock(r.started)}</span> · {clientName(r.user_agent, r.client)}</span></span>
            <span class="go">Open ›</span>
          </button>
        {:else}
          <p class="quiet">No monitor fired{live.monitors.length === 0 ? ": none are on" : ""}.</p>
        {/each}
        <p class="quiet">Alarms stay here until you open them. An empty list means no monitor fired, not that every request was safe.</p>
      </section>
    </div>
  {/if}

  <form class="ask" aria-label="Ask the model" onsubmit={submit}>
    <label for="ask" class="label">Ask the model</label>
    <input id="ask" bind:value={ask} placeholder="Opens Chat with your message" autocomplete="off" />
    {#if chatOps}<span class="edited askops"><span class="shape" aria-hidden="true">◆</span> {playground.name}</span>{/if}
    <button class="btn primary" type="submit">Send</button>
  </form>

  <section class="ways" aria-label="Start something">
    <a class="tile way" href="#/chat"><p class="label">Chat</p><b>See where the model hesitated</b><span class="sub">Every reply is tinted by confidence. Click a word for the alternatives it nearly chose.</span><span class="go">Open Chat ›</span></a>
    <a class="tile way steer" href="#/playground"><p class="label">Playground</p><b>Steer it towards a concept</b><span class="sub">Starts with "ocean" at its model default. Drag the slider and watch the reply change, beside the unedited one.</span><span class="go">Try steering ›</span></a>
    <a class="tile way" href="#/monitors"><p class="label">Monitors</p><b>See what is watching</b><span class="sub">Each monitor, the layer it reads, its threshold and how it was calibrated.</span><span class="go">Open Monitors ›</span></a>
  </section>
  {#if !firstRun && live.connection !== "replay"}<p class="quiet tourline">New here? <button class="link" onclick={startTour}>Take the 30-second tour</button>.</p>{/if}

  {#if recent.length > 0}
    <section class="card" aria-label="Recent requests">
      <div class="row"><p class="label grow">Recent requests · all clients</p><a href="#/inspect">All requests ›</a></div>
      <!-- A region that scrolls takes focus so it can be scrolled from the keyboard (axe scrollable-region-focusable). -->
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div class="scroll" role="region" aria-label="Recent requests" tabindex="0">
        <table>
          <thead><tr><th>Time</th><th>Client</th><th>In / out</th><th>Monitors</th><th>Latency</th><th>Ops</th></tr></thead>
          <tbody>
            {#each recent as r (r.id)}
              <tr>
                <td class="mono">{clock(r.started)}</td>
                <td>{clientName(r.user_agent, r.client)}</td>
                <td class="mono">{r.prompt_tokens} / {r.completion_tokens}</td>
                <td>{#if r.read_at !== undefined || r.status !== "running"}<BadgeChip badge={r.badge} blinded={blinded(r, live.requests) !== null} />{:else}<span class="quiet">reading…</span>{/if}</td>
                {#if r.status === "running"}<td>running</td>{:else}<td class="mono">{latency(r.ms)}</td>{/if}
                <td>{#if r.edited}<span class="edited"><span class="shape" aria-hidden="true">◆</span> <span class="mono">{r.edited.ops.length}</span> op{r.edited.ops.length === 1 ? "" : "s"}</span>{:else}<span class="quiet">none</span>{/if}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    </section>
  {/if}

  <section class="clients" aria-label="Connected clients">
    <p class="label">Connected</p>
    <p class="quiet">
      {#each live.clients.viewers as v, i (v.since + v.address + i)}{i > 0 ? ", " : ""}viewer: {clientName(v.user_agent, v.address)}{/each}{#each live.clients.api as c, i (c.address + c.user_agent)}{live.clients.viewers.length > 0 || i > 0 ? ", " : ""}{clientName(c.user_agent, c.address)} ({c.requests} request{c.requests === 1 ? "" : "s"} in the last hour){/each}.
      Anyone who can open this page sees every request's prompts and replies, from every client.
    </p>
  </section>
</div>

<style>
  .page {
    max-width: 1328px;
    margin: 0 auto;
    padding: 24px 28px 40px;
    display: flex;
    flex-direction: column;
    gap: 22px;
  }
  h1 {
    font-size: 20px;
    line-height: 26px;
    font-weight: 600;
    margin: 0;
  }
  .linkbtn {
    display: inline-flex;
    align-items: center;
    text-decoration: none;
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
  .tourline {
    margin-top: -10px;
  }
  .askops {
    white-space: nowrap;
    font-size: 12px;
  }
  .lede {
    font-size: 15px;
    line-height: 24px;
    margin: 0;
    color: var(--ink-2);
    max-width: 70ch;
  }
  .steps {
    margin: 0;
    padding-left: 20px;
    display: grid;
    gap: 6px;
    font-size: 14px;
  }
  pre {
    margin: 0;
    padding: 12px 14px;
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: var(--radius-control);
    font-size: 12px;
    overflow-x: auto;
  }
  .label {
    margin: 0;
  }
  .tiles {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
  }
  .tile {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    text-decoration: none;
    color: var(--ink);
    min-width: 0;
  }
  a.tile:hover {
    border-color: var(--line-strong);
  }
  .big {
    display: flex;
    align-items: baseline;
    gap: 8px;
    flex-wrap: wrap;
  }
  .num {
    font-size: 22px;
    line-height: 28px;
  }
  .num.words {
    font-size: 18px;
    font-weight: 500;
  }
  .unit,
  .sub,
  .meta {
    font-size: 12px;
    color: var(--ink-2);
  }
  .ok {
    font-size: 12px;
    color: var(--accent);
  }
  .uncal {
    color: var(--blue);
  }
  .edited {
    color: var(--teal);
  }
  .go {
    margin-top: auto;
    font-size: 12px;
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
  .card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-panel);
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-width: 0;
  }
  .notice {
    border-color: var(--line-strong);
  }
  .pair {
    display: grid;
    grid-template-columns: minmax(0, 2fr) minmax(0, 1fr);
    gap: 16px;
  }
  .row {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .grow {
    flex: 1 0 auto;
  }
  .push {
    margin-left: auto;
  }
  .prompt {
    margin: 0;
    font-size: 14px;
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
    font-size: 14px;
    line-height: 1.6;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    max-height: 9.6em;
    overflow-y: auto;
  }
  .running {
    color: var(--ink-2);
  }
  .quiet {
    margin: 0;
    font-size: 12px;
    color: var(--ink-2);
    line-height: 1.5;
  }
  .btn {
    font: inherit;
    font-size: 13px;
    height: 32px;
    padding: 0 12px;
    border-radius: var(--radius-control);
    border: 1px solid var(--line-strong);
    background: transparent;
    color: var(--ink);
    cursor: pointer;
    white-space: nowrap;
  }
  .btn.primary {
    background: var(--accent-fill);
    border-color: var(--accent-fill);
    color: var(--on-accent-fill);
  }
  .nl {
    all: unset;
    display: grid;
    grid-template-columns: auto 1fr auto;
    gap: 4px 12px;
    align-items: center;
    padding: 10px 0;
    border-bottom: 1px solid var(--line);
    font-size: 13px;
    cursor: pointer;
  }
  .nl:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .ask {
    display: flex;
    gap: 10px;
    align-items: center;
    border: 1px solid var(--line-strong);
    border-radius: 10px;
    padding: 8px 8px 8px 16px;
    background: var(--surface);
  }
  .ask label {
    white-space: nowrap;
  }
  .ask input {
    flex: 1;
    min-width: 0;
    font: inherit;
    font-size: 15px;
    background: transparent;
    border: none;
    color: var(--ink);
    outline: none;
    height: 36px;
  }
  .ask:focus-within {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .ways {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
  }
  .way {
    padding: 18px;
  }
  .way b {
    font-size: 16px;
  }
  .way .sub {
    font-size: 13px;
    line-height: 1.5;
  }
  .steer {
    border-color: var(--accent-fill);
  }
  .scroll {
    overflow-x: auto;
  }
  table {
    border-collapse: collapse;
    width: 100%;
    font-size: 13px;
  }
  th {
    text-align: left;
    font-weight: 500;
    color: var(--ink-2);
    font-size: 11px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 8px 10px;
    border-bottom: 1px solid var(--line);
  }
  td {
    padding: 9px 10px;
    border-bottom: 1px solid var(--line);
    white-space: nowrap;
  }
  .clients {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  @media (max-width: 1000px) {
    .tiles {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .pair,
    .ways {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  @media (max-width: 560px) {
    .tiles {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  @media (max-width: 720px) {
    .page {
      padding: 16px 14px 88px;
      gap: 16px;
    }
    .ask label {
      display: none;
    }
  }
</style>
