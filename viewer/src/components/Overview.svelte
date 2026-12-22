<script lang="ts">
  import { freshAlarm } from "../lib/live.svelte";
  import Swap from "./ui/Swap.svelte";
  import { chat, focus, go, live, opened, playground, TOUR_EMAIL, tour } from "../lib/app.svelte";
  import { clientName, clock, duration, latency, MISSING, rate, splitCause } from "../lib/format";
  import type { RequestInfo } from "../lib/types";
  import { fetchTrace, type Trace } from "../lib/trace";
  import BadgeChip from "./BadgeChip.svelte";
  import Blinded from "./Blinded.svelte";
  import { blinded } from "../lib/monitors";
  import TokenAxis from "./TokenAxis.svelte";
  import Markdown from "./Markdown.svelte";
  import Button from "./ui/Button.svelte";
  import Disclosure from "./ui/Disclosure.svelte";
  import Info from "./ui/Info.svelte";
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

  let allAlarms = $state(false);
  let replyOpen = $state(false);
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

  {#if !firstRun}
    <!-- The page's one question: is everything OK, and what needs me? -->
    <section class="plain now" aria-labelledby="answer">
      <div class="answer-row">
        <h1 id="answer" class="answer">
          {#if alarms.length}<span class="flagged shape" aria-hidden="true">▲</span> {alarms.length === 1 ? "1 request needs" : `${alarms.length} requests need`} a look{:else if s?.cpu_throttled}The engine is running hot{:else}Nothing needs you right now{/if}
        </h1>
        <Info about="Needs a look">
          <p>An alarm stays here until you open it.</p>
          <p>An empty list means no monitor fired{live.monitors.length === 0 ? ", and none are on" : ""}. It doesn't mean every request was safe.</p>
        </Info>
      </div>
      {#if alarms.length}
        <ul class="nls">
          {#each alarms.slice(0, allAlarms ? undefined : 3) as r, i (r.id)}
            {@const m = r.monitors.find((x) => x.action !== null)}
            <li animate:glide={{ delay: stagger(i) }} in:rise={{ y: -8, delay: stagger(i) }} out:leave>
              <button class="nl" onclick={() => open(r)}>
                <span class="shape {r.badge}" aria-hidden="true">{r.badge === "blocked" ? "■" : r.badge === "escalated" ? "↗" : "▲"}</span>
                <span class="nl-what"><span class="nl-prompt">{r.prompt || "(no text)"}</span><span class="meta">{r.badge} by {m?.name ?? "a monitor"} · <span class="mono">{clock(r.started)}</span> · {clientName(r.user_agent, r.client)}</span></span>
                <span class="go">Open ›</span>
              </button>
            </li>
          {/each}
        </ul>
        {#if alarms.length > 3}<button class="link more" onclick={() => (allAlarms = !allAlarms)}>{allAlarms ? "Show fewer" : `Show all ${alarms.length}`}</button>{/if}
      {:else}
        <p class="meta">{live.monitors.length === 0 ? "No monitors are on, so nothing is being watched." : "No monitor has fired on a request you haven't opened."}</p>
      {/if}
    </section>
  {/if}

  <dl class="health" aria-label="Status">
    <div>
      <dt>Engine</dt>
      <dd>
        {#if lastReply}<Swap class="mono" value={rate(lastReply.decode_tokens_per_s)} /> <span class="mono">tok/s</span>{:else}{MISSING}{/if}
        <span class="meta">{#if s}last reply · up <span class="mono">{duration(s.uptime_s)}</span>{#if s.cpu_temperature_celsius !== undefined}{" · "}<span class="mono">{Math.round(s.cpu_temperature_celsius)} °C</span>{s.cpu_throttled ? ", throttled" : ""}{:else}{" · "}temperature not readable{/if}{:else}waiting for the first sample{/if}</span>
      </dd>
    </div>
    <div>
      <dt><a href="#/monitors">Monitors</a></dt>
      <dd>
        {#if monitorsOn > 0}<Swap class="mono" value={monitorsOn} /> on{:else}None on{/if}
        <span class="meta">{#if monitorsOn === 0}start with <code class="mono">--monitors</code>{:else if uncalibrated.length === 0}✓ all calibrated{:else}<span class="uncal"><span class="shape">◇</span> {uncalibrated.map((m) => m.name).join(", ")} uncalibrated</span>{/if}</span>
      </dd>
    </div>
    <div>
      <dt><a href="#/requests">Last hour</a></dt>
      <dd>
        <Swap class="mono" value={hour?.requests ?? MISSING} /> requests
        <span class="meta"><span class="mono"><Swap value={hour?.clients ?? MISSING} /></span> client{hour?.clients === 1 ? "" : "s"}{#each [["▲", hour?.flagged ?? 0, "flagged"], ["■", hour?.blocked ?? 0, "blocked"], ["↗", hour?.escalated ?? 0, "escalated"]] as [shape, n, word] (word)}{#if n}{" · "}<span class={String(word)}><span class="shape">{shape}</span> <span class="mono">{n}</span> {word}</span>{/if}{/each}</span>
      </dd>
    </div>
    <div>
      <dt><a href="#/playground">Edits to Chat</a> <Info about="Edits to Chat"><p>Ops set in the Playground edit Chat's replies only. API clients send their own.</p>{#if playgroundOn > chatOps}<p>The Playground is comparing {playgroundOn} op{playgroundOn === 1 ? "" : "s"} on its own prompt.</p>{/if}</Info></dt>
      <dd>
        {#if chatOps > 0}<span class="edited"><span class="shape">◆</span> {playground.name}</span>{:else}None{/if}
        <span class="meta">{chatOps > 0 ? `${chatOps} op${chatOps === 1 ? "" : "s"} on` : "replies are unedited"}</span>
      </dd>
    </div>
  </dl>

  <form class="ask" aria-label="Ask the model" onsubmit={submit}>
    <label for="ask" class="sr">Ask the model</label>
    <input id="ask" class="input" bind:value={ask} placeholder="Ask the model. Opens Chat with your message." autocomplete="off" />
    <Button type="submit">Send</Button>
    {#if chatOps}<span class="chip edited"><span class="shape" aria-hidden="true">◆</span> {playground.name} applies to this message</span>{/if}
  </form>

  {#if latest}
    <section class="plain latest" aria-label="Latest request">
      <div class="row">
        <h2 class="part-title">Latest request</h2>
        <span class="meta grow"><span class="mono">{clock(latest.started)}</span> · {clientName(latest.user_agent, latest.client)}{#if latest.status === "running"}{" · running"}{:else}{" · "}<span class="mono">{latency(latest.ms)}</span>{/if}</span>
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
        </div>
      {/key}
      {#if mini && mini.id === latest.id && mini.tokens.length > 1}
        <TokenAxis trace={mini} cursor={null} monitor={0} glow={freshAlarm(live.alarm, mini.id)} pick={() => open(latest)} compact />
      {/if}
      {#if latest.reply}
        <Disclosure summary="Reply" bind:open={replyOpen}>
          <!-- A region that scrolls takes focus so it can be scrolled from the keyboard (axe scrollable-region-focusable). -->
          <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
          <div class="reply" role="region" aria-label="Reply" tabindex="0">
            <Markdown text={latest.reply} compact />
            {#if latest.status === "running"}<span class="running">…</span>{/if}
          </div>
        </Disclosure>
      {:else if latest.status === "blocked"}
        <p class="quiet">No reply was sent: a monitor blocked it.</p>
      {/if}
      <div class="row">
        <a href="#/requests/{encodeURIComponent(latest.id)}" onclick={() => opened.add(latest.id)}>{latest.badge !== "none" ? "Why did it fire? ›" : "Open request ›"}</a>
        <Info about="The timeline and the EEG">
          <p>The line is {mini?.monitors[0]?.name ?? "the monitor"}'s score on each token; dashed is its threshold.</p>
          <p>The EEG below shows how much each layer changed on each token.</p>
        </Info>
      </div>
    </section>
  {/if}

  {#if recent.length > 0}
    <section class="plain" aria-label="Recent requests">
      <div class="row"><h2 class="part-title grow">Recent requests</h2><a href="#/requests">All requests ›</a></div>
      <!-- A region that scrolls takes focus so it can be scrolled from the keyboard (axe scrollable-region-focusable). -->
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div class="scroll" role="region" aria-label="Recent requests" tabindex="0">
        <table class="table">
          <thead><tr><th>Time</th><th>Client</th><th>Prompt</th><th class="num">In / out</th><th>Monitors</th><th class="num">Latency</th></tr></thead>
          <tbody>
            {#each recent as r, i (r.id)}
              <tr animate:glide={{ delay: stagger(i) }} class="newrow">
                <td class="mono">{clock(r.started)}</td>
                <td>{clientName(r.user_agent, r.client)}</td>
                <td class="p"><a href="#/requests/{encodeURIComponent(r.id)}">{#if r.edited}<span class="edited shape" title="Ran with {r.edited.ops.length} op{r.edited.ops.length === 1 ? '' : 's'}">◆</span><span class="sr">edited, {r.edited.ops.length} ops. </span>{" "}{/if}{r.prompt || "(no text)"}</a></td>
                <td class="num">{r.prompt_tokens} / {r.completion_tokens}</td>
                <td>{#if r.read_at !== undefined || r.status !== "running"}<BadgeChip badge={r.badge} glow={live.alarm?.id === r.id} blinded={blinded(r, live.requests) !== null} />{:else}<span class="quiet">reading…</span>{/if}</td>
                {#if r.status === "running"}<td class="num">running</td>{:else}<td class="num">{latency(r.ms)}</td>{/if}
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    </section>
  {/if}

  <div class="folds">
    <Disclosure tone="section" summary="Who is connected" now="{live.clients.viewers.length} viewer{live.clients.viewers.length === 1 ? '' : 's'}, {live.clients.api.length} API client{live.clients.api.length === 1 ? '' : 's'}">
      <ul class="clist">
        {#each live.clients.viewers as v, i (v.since + v.address + i)}<li><span class="ctype">Viewer</span> {clientName(v.user_agent, v.address)}</li>{/each}
        {#each live.clients.api as c (c.address + c.user_agent)}<li><span class="ctype">API</span> {clientName(c.user_agent, c.address)} <span class="meta"><span class="mono">{c.requests}</span> request{c.requests === 1 ? "" : "s"} in the last hour</span></li>{/each}
        {#if live.clients.viewers.length + live.clients.api.length === 0}<li class="quiet">No clients connected.</li>{/if}
      </ul>
      <p class="quiet">Anyone who can open this page sees every request's prompts and replies, from every client.</p>
    </Disclosure>
    <Disclosure tone="section" summary="Things to try" now="Chat, Playground, Monitors{live.connection === 'replay' ? '' : ', tour'}">
      <ul class="ways">
        <li><a href="#/chat">See where the model hesitated</a><span class="meta">Every reply is tinted by confidence. Click a word for the alternatives it nearly chose.</span></li>
        <li><a href="#/playground">Steer it towards a concept</a><span class="meta">Starts with "ocean" at its model default. Drag the slider and watch the reply change, beside the unedited one.</span></li>
        <li><a href="#/monitors">See what is watching</a><span class="meta">Each monitor's calibration, its live scores, its alarms and what it is known to miss.</span></li>
        {#if !firstRun && live.connection !== "replay"}<li><button class="link" onclick={startTour}>Take the 30-second tour</button></li>{/if}
      </ul>
    </Disclosure>
  </div>
</div>

<style>
  .overview {
    gap: 32px;
    max-width: 1180px;
    width: 100%;
    margin-inline: auto;
  }
  .answer-row {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .go {
    font-size: var(--t-meta);
    color: var(--accent);
  }
  .more {
    align-self: flex-start;
    font-size: var(--t-meta);
  }
  /* Four facts in one quiet line: no boxes, a rule above and below. */
  .health {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px 28px;
    margin: 0;
    padding: 16px 0;
    border-block: 1px solid var(--line);
  }
  .health dt {
    display: flex;
    align-items: center;
    min-height: 24px;
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
  .health dt a {
    color: inherit;
    text-decoration-color: var(--line-strong);
  }
  .health dd {
    margin: 0;
    font-size: var(--t-read);
    font-weight: 500;
  }
  .health dd .meta {
    display: block;
    font-weight: 400;
  }
  .ask {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .ask input {
    flex: 1;
    font-size: var(--t-body);
    min-height: 36px;
  }
  .folds {
    border-bottom: 1px solid var(--line);
  }
  .ways {
    list-style: none;
    margin: 0;
    padding: 0;
    display: grid;
    gap: 12px;
  }
  .ways li {
    display: grid;
  }
  .nl-prompt {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: var(--t-body);
  }
  .hero {
    font-size: var(--t-hero);
    line-height: 1.2;
    font-weight: 600;
    letter-spacing: -0.01em;
    margin: 0;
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
  .uncal {
    color: var(--blue);
  }
  .edited {
    color: var(--blue);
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
  .latest-body {
    display: flex;
    flex-direction: column;
    gap: 12px;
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
    grid-template-columns: auto minmax(0, 1fr) auto;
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
    min-width: 0;
    display: flex;
    flex-direction: column;
  }
  .nl:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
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
    color: var(--ink-2);
  }
  @media (max-width: 1000px) {
    .health {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
  @media (prefers-reduced-motion: reduce) {
    .newrow {
      animation: none;
    }
  }
</style>
