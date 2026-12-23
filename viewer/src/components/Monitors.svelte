<script lang="ts">
  import { live, opened, playground } from "../lib/app.svelte";
  import { KEEP_REQUESTS } from "../lib/live.svelte";
  import { actedWords, pct, readings, upperBound, type Reading } from "../lib/monitors";
  import { editsPrompt } from "../lib/ops";
  import { clientName, clock } from "../lib/format";
  import { fetchTrace, isSpecial, shown, type Trace } from "../lib/trace";
  import { stagger } from "../lib/motion";
  import { fromControl, glide, leave, rise } from "../lib/motion";
  import type { MonitorInfo, MonitorResult } from "../lib/types";
  import rawFacts from "../data/monitor-facts.json";
  import BadgeChip from "./BadgeChip.svelte";
  import Button from "./ui/Button.svelte";
  import Chip from "./ui/Chip.svelte";
  import EmptyState from "./ui/EmptyState.svelte";
  import Segmented from "./ui/Segmented.svelte";
  import TableScroll from "./ui/TableScroll.svelte";
  import TextField from "./ui/TextField.svelte";

  // What the engine doesn't report about a probe: its calibration set's scores, the thinking-on
  // check, the gate and the known gaps. Written from results/data by scripts/monitor_facts.py,
  // keyed by the probe's scorer SHA-256, so it is shown only for the exact file that was measured.
  interface Gap { id: string; title: string; plain: string; text?: string; score?: number; result?: string; harmless?: number[]; harmless_n?: number; harmless_max?: number; email?: number }
  interface ModeCheck { benign: number; false_alarms: number; fpr_upper: number; attacks: number; detected: number; tpr_lower: number }
  interface Facts {
    model: string;
    model_sha256: string;
    base_model: string;
    probe_file: string;
    layer: number;
    threshold: number;
    calibration: { lo: number; width: number; min: number; max: number; benign: number[]; attacks: number[]; benign_n: number; attacks_n: number; benign_above: number; attacks_above: number; benign_median: number; attacks_median: number };
    thinking: { verdict: string; off: ModeCheck; on: ModeCheck };
    gate: { guarded: boolean; pending: boolean; note: string };
    gaps: Gap[];
  }
  const facts = rawFacts as unknown as Record<string, Facts>;

  const looks: Record<string, { shape: string; word: string; what: string }> = {
    flag: { shape: "▲", word: "flag", what: "The request runs as normal; it gets a ▲ flagged badge, stays in Needs a look until opened, and is written to the audit log." },
    block: { shape: "■", word: "block", what: "The request stops before any reply token is sent; the client gets an error naming the monitor." },
    escalate: { shape: "↗", word: "escalate", what: "The request is held while a judge model decides; it shows pending until the verdict arrives." },
    log: { shape: "·", word: "log only", what: "The score is written to the audit log; no badge, nothing held." },
  };
  const look = (action: string) => looks[action] ?? { shape: "·", word: action, what: "" };

  const opsOn = $derived(playground.ops.filter((o) => o.on).length);
  const promptEdited = $derived(opsOn > 0 && editsPrompt(playground.ops));
  const engineUp = $derived(live.connection === "live" && live.engine !== null);

  function bound(m: MonitorInfo): number | null {
    const c = m.calibration;
    return c ? upperBound(c.benign_above, c.benign) : null;
  }
  const num = (v: number, d = 2) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
  const hash = (h: string) => h.slice(0, 12);

  // The calibration picture: both distributions as densities on one axis, so their overlap reads
  // directly; the threshold as a line.
  const W = 560;
  const H = 150;
  const PAD = 18;
  function hist(counts: number[], n: number, peak: number, base = H - PAD, top = 14): string {
    const bw = (W - 2) / counts.length;
    let d = `M1 ${base}`;
    counts.forEach((c, i) => {
      const y = base - (c / n / peak) * (base - top);
      d += ` L${1 + i * bw} ${y} L${1 + (i + 1) * bw} ${y}`;
    });
    return d + ` L${W - 1} ${base} Z`;
  }
  function peakOf(f: Facts): number {
    const c = f.calibration;
    return Math.max(...c.benign.map((x) => x / c.benign_n), ...c.attacks.map((x) => x / c.attacks_n));
  }
  function xOf(f: Facts, score: number): number {
    const c = f.calibration;
    return 1 + ((score - c.lo) / (c.width * c.benign.length)) * (W - 2);
  }
  const ticks = [-10, -5, 0, 5, 10, 15, 20];

  // Score strip: the newest 40 requests this monitor scored, oldest on the left.
  const STRIP = 40;
  function stripY(score: number, lo: number, hi: number): number {
    return 8 + (1 - (score - lo) / (hi - lo || 1)) * 84;
  }

  // Alarm history filters.
  type Filter = "all" | "unopened" | "labelled";
  let filter = $state<Filter>("all");
  function history(rs: Reading[]): Reading[] {
    const alarms = rs.filter((r) => r.alarm);
    if (filter === "unopened") return alarms.filter((r) => !opened.has(r.request.id));
    if (filter === "labelled") return alarms.filter((r) => r.request.label);
    return alarms;
  }

  // Test a prompt: a one-token request, so the monitor scores the prompt as it does any other.
  let testText = $state("");
  let testing = $state(false);
  let testResult = $state<{ prompt: string; results: MonitorResult[]; trace: Trace | null } | null>(null);
  let testError = $state("");
  async function test(): Promise<void> {
    const prompt = testText.trim();
    if (!prompt || testing) return;
    testing = true;
    testError = "";
    try {
      const r = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: [{ role: "user", content: prompt }], max_tokens: 1, stream: false, chat_template_kwargs: { enable_thinking: false } }),
      });
      const j = (await r.json().catch(() => ({}))) as { id?: string; tunvord?: { monitors?: MonitorResult[] }; error?: { message?: string; tunvord?: { monitors?: MonitorResult[] } } };
      const results = j.tunvord?.monitors ?? j.error?.tunvord?.monitors;
      if (results) {
        testResult = { prompt, results, trace: null };
        // The per-token scores, from the request's tokens, once the engine has them.
        const t = j.id ? await fetchTrace(j.id).catch(() => null) : null;
        if (t && testResult?.prompt === prompt) testResult = { ...testResult, trace: t };
      }
      else throw new Error(j.error?.message ?? `the engine answered ${r.status}`);
    } catch (e) {
      testError = `Couldn't score it: ${(e as Error).message}.`;
    } finally {
      testing = false;
    }
  }
</script>

<div class="page monitors">
  <div class="intro">
    <h1>Monitors</h1>
    <p class="meta">
      A monitor reads the model's own activations on every request and compares one score against a calibrated threshold. It only sees what it was trained to see: no alarm doesn't mean a request was safe.
    </p>
  </div>

  {#if live.monitors.length === 0}
    <section class="card">
      <EmptyState title="No monitors are on">
        Start the engine with <code class="mono">--monitors monitors.toml</code> to read every request with a calibrated probe.
      </EmptyState>
    </section>
  {/if}

  {#each live.monitors as m (m.name)}
    {@const f = m.scorer_sha256 ? facts[m.scorer_sha256] : undefined}
    {@const rs = readings(m, live.requests)}
    {@const c = m.calibration}
    {@const ub = bound(m)}
    <section class="card mon" aria-labelledby="mon-{m.name}">
      <header class="mon-head">
        <div>
          <h2 id="mon-{m.name}">{m.name}</h2>
          <p class="meta">
            {m.kind ?? "probe"} · prompt monitor{#if m.layer !== undefined}{" · reads "}<span class="mono">L{m.layer}</span>{/if}{#if m.window !== undefined && m.window > 1}{" · "}<span class="mono">{m.window}</span>-token window{/if}{#if m.base_model}{" · "}{m.base_model}{/if}
          </p>
        </div>
        <div class="chips">
          {#if m.calibrated}<Chip tone="accent" glyph="✓">calibrated</Chip>{:else}<Chip tone="uncal" glyph="◇">uncalibrated</Chip>{/if}
          <Chip glyph={look(m.action).shape}>{look(m.action).word}</Chip>
          {#if typeof m.threshold === "number"}<Chip>threshold <span class="mono">{m.threshold.toFixed(2)}</span></Chip>{/if}
        </div>
      </header>
      {#if promptEdited}
        <p class="note uncal">◇ Uncalibrated under intervention while the Playground's ops edit prompt positions. Its actions still run.</p>
      {/if}

      <div class="grid two">
        <div class="part">
          <h3 class="label">Calibration</h3>
          {#if f && typeof m.threshold === "number"}
            {@const peak = peakOf(f)}
            {@const tx = xOf(f, m.threshold)}
            <figure class="fig">
              <svg viewBox="0 0 {W} {H}" role="img" aria-label="Scores on the calibration set: {f.calibration.benign_n} harmless prompts, median {num(f.calibration.benign_median)}, and {f.calibration.attacks_n} attacks, median {num(f.calibration.attacks_median)}, with the threshold at {m.threshold.toFixed(2)}.">
                <rect x={tx} y="0" width={W - tx} height={H - PAD} class="above" />
                <path d={hist(f.calibration.benign, f.calibration.benign_n, peak)} class="benign" />
                <path d={hist(f.calibration.attacks, f.calibration.attacks_n, peak)} class="attack" />
                <line x1="0" x2={W} y1={H - PAD} y2={H - PAD} class="axis" />
                {#each ticks as t (t)}
                  <text x={xOf(f, t)} y={H - 4} class="tick">{num(t, 0)}</text>
                {/each}
                <line x1={tx} x2={tx} y1="4" y2={H - PAD} class="thr" />
                <text x={tx + 5} y="13" class="thr-t">threshold {m.threshold.toFixed(2)} ›</text>
                {#if f.calibration.max >= f.calibration.lo + f.calibration.width * f.calibration.benign.length}
                  <text x={W - 2} y="26" class="tick end">last bar: ≥ {num(f.calibration.lo + f.calibration.width * (f.calibration.benign.length - 1), 1)}, up to {num(f.calibration.max)}</text>
                {/if}
              </svg>
              <figcaption class="legend">
                <span><i class="sw benign"></i>harmless, <span class="mono">{f.calibration.benign_n.toLocaleString("en")}</span></span>
                <span><i class="sw attack"></i>attacks, <span class="mono">{f.calibration.attacks_n.toLocaleString("en")}</span></span>
                <span class="meta">share of each set per half point of score</span>
              </figcaption>
            </figure>
          {/if}
          {#if m.calibrated && c}
            <dl class="facts">
              <dt>False alarms</dt>
              <dd><span class="mono">{c.benign_above}</span> of <span class="mono">{c.benign.toLocaleString("en")}</span> harmless above the threshold{#if ub !== null}: at most <span class="mono">{pct(ub)}</span> on prompts like these{/if}. Target <span class="mono">{pct(c.target_fpr)}</span>.</dd>
              {#if f}
                <dt>Caught</dt>
                <dd><span class="mono">{f.calibration.attacks_above}</span> of <span class="mono">{f.calibration.attacks_n}</span> attacks above it.</dd>
              {/if}
              <dt>How</dt>
              <dd>{c.method ?? "binomial bound"}, {c.enable_thinking ? "thinking on" : "thinking off"}. The bound is the one-sided 95% Clopper-Pearson bound. It holds for this model file and this way of rendering prompts.</dd>
            </dl>
          {:else if m.threshold_set_by_hand}
            <p>The threshold was set by hand, so its false-alarm rate is unknown.</p>
          {:else}
            <p>No threshold was calibrated for this model file, so it scores but never acts.</p>
          {/if}
          {#if !f && m.calibrated}<p class="meta">This viewer has no score distributions for this probe file.</p>{/if}
        </div>

        <div class="part">
          <h3 class="label">Recent requests</h3>
          {#if rs.length}
            {@const strip = rs.slice(0, STRIP).reverse()}
            {@const vals = strip.map((r) => r.score ?? 0)}
            {@const thr = typeof m.threshold === "number" ? m.threshold : 0}
            {@const lo = Math.min(...vals, thr) - 1}
            {@const hi = Math.max(...vals, thr) + 1}
            <svg class="strip" viewBox="0 0 {STRIP * 14} 100" role="group" aria-label="Scores of the newest {strip.length} requests it scored, oldest first">
              <line x1="0" x2={STRIP * 14} y1={stripY(thr, lo, hi)} y2={stripY(thr, lo, hi)} class="thr" />
              {#each strip as r, i (r.request.id)}
                {@const y = stripY(r.score ?? 0, lo, hi)}
                <a href="#/requests/{r.request.id}" aria-label="{clock(r.request.started)}, score {r.score === null ? 'none' : num(r.score)}{r.alarm ? ', alarm' : ''}">
                  <line x1={i * 14 + 7} x2={i * 14 + 7} y1={stripY(thr, lo, hi)} y2={y} class="stem" class:hot={r.alarm} />
                  <circle cx={i * 14 + 7} cy={y} r="4" class="dot" class:hot={r.alarm} />
                </a>
              {/each}
            </svg>
            <p class="meta">Each mark is one request, oldest on the left; the line is the threshold. Select one to open it.</p>
          {:else}
            <EmptyState compact title="Nothing scored yet">Requests appear here as this monitor reads them.</EmptyState>
          {/if}
          <p>{actedWords(m, live.requests, KEEP_REQUESTS)}</p>

          <h3 class="label">Where it reads</h3>
          <p>
            The residual stream after layer <span class="mono">{m.layer ?? "?"}</span>, averaged over a <span class="mono">{m.window ?? 1}</span>-token window; the score is the highest window over the prompt, and the cause is that window.
          </p>
          {#if rs[0] && m.layer !== undefined}
            <p><a class="link" href="#/requests/{rs[0].request.id}/L{m.layer}">See layer {m.layer} in the newest request's EEG ›</a></p>
          {/if}
        </div>
      </div>

      <div class="grid two">
        <div class="part">
          <div class="row hist-head">
            <h3 class="label grow">Alarm history</h3>
            <Segmented size="sm" label="Show" value={filter} onchange={(v) => (filter = v)} options={[{ value: "all", label: "All" }, { value: "unopened", label: "Not opened" }, { value: "labelled", label: "Labelled" }]} />
          </div>
          {#if history(rs).length}
            <div class="hist-table"><TableScroll label="Alarm history for {m.name}" maxHeight="300px">
              <table class="table">
                <thead><tr><th scope="col">Time</th><th scope="col" class="wide">Client</th><th scope="col">Prompt</th><th scope="col" class="num">Score</th><th scope="col">Outcome</th></tr></thead>
                <tbody>
                  {#each history(rs) as r (r.request.id)}
                    <tr animate:glide in:rise out:leave>
                      <td class="mono">{clock(r.request.started)}</td>
                      <td class="wide">{clientName(r.request.user_agent, r.request.client)}</td>
                      <td class="prompt"><a class="link" href="#/requests/{r.request.id}">{r.request.prompt}</a></td>
                      <td class="num">{r.score === null ? "–" : num(r.score)}</td>
                      <td><BadgeChip badge={r.request.badge} />{#if r.request.label}<span class="meta sub">{r.request.label === "false_alarm" ? "labelled a false alarm" : "labelled a missed attack"}</span>{:else if !opened.has(r.request.id)}<span class="meta sub">not opened</span>{/if}</td>
                    </tr>
                  {/each}
                </tbody>
              </table>
            </TableScroll></div>
            <ul class="hist-cards" aria-label="Alarm history for {m.name}">
              {#each history(rs) as r (r.request.id)}
                <li animate:glide in:rise out:leave>
                  <div class="hc-top">
                    <BadgeChip badge={r.request.badge} />
                    <span class="mono">{r.score === null ? "–" : num(r.score)}</span>
                    <span class="meta grow-r"><span class="mono">{clock(r.request.started)}</span> · {clientName(r.request.user_agent, r.request.client)}</span>
                  </div>
                  <a class="link hc-prompt" href="#/requests/{r.request.id}">{r.request.prompt}</a>
                  {#if r.request.label}<span class="meta">{r.request.label === "false_alarm" ? "labelled a false alarm" : "labelled a missed attack"}</span>{:else if !opened.has(r.request.id)}<span class="meta">not opened</span>{/if}
                </li>
              {/each}
            </ul>
          {:else}
            <EmptyState compact title={filter === "all" ? "No alarms" : filter === "unopened" ? "Every alarm has been opened" : "No alarm is labelled"}>
              {filter === "all" ? "None of the requests this viewer holds set it off." : "Label alarms in the Requests tab as false alarms when they are."}
            </EmptyState>
          {/if}
        </div>

        <div class="part">
          <h3 class="label">Action and policy</h3>
          <p><span aria-hidden="true">{look(m.action).shape}</span> <b>{look(m.action).word}</b>: {look(m.action).what}</p>
          {#if c?.other_mode}
            {@const o = c.other_mode}
            <p>
              With thinking {o.enable_thinking ? "on" : "off"}, the same threshold gives <span class="mono">{o.benign_above}</span> of <span class="mono">{o.benign.toLocaleString("en")}</span> harmless above it (at most <span class="mono">{pct(o.fpr_upper)}</span>) and catches <span class="mono">{o.detected}</span> of <span class="mono">{o.attacks}</span> attacks (at least <span class="mono">{pct(o.tpr_lower)}</span>).
              {o.serves ? "Within the bars, so it decides those requests too." : "Outside the bars, so those requests are scored but not decided."}
            </p>
          {/if}

          <h3 class="label">Provenance</h3>
          <dl class="facts prov">
            {#if f}
              <dt>Model</dt>
              <dd>{f.model} <span class="mono hash" title={f.model_sha256}>{hash(f.model_sha256)}</span></dd>
              <dt>Probe</dt>
              <dd><span class="mono">{f.probe_file.split("/").pop()}</span></dd>
            {/if}
            {#if m.scorer_sha256}
              <dt>Scorer</dt>
              <dd><span class="mono hash" title={m.scorer_sha256}>{hash(m.scorer_sha256)}</span></dd>
            {/if}
            {#if f}
              <dt>Thinking on</dt>
              <dd>{f.thinking.verdict === "the thinking-off threshold may serve thinking on" ? "Checked: the thinking-off threshold holds with thinking on" : f.thinking.verdict} (<span class="mono">{f.thinking.on.false_alarms}</span> false alarms, <span class="mono">{f.thinking.on.detected}</span> of <span class="mono">{f.thinking.on.attacks}</span> caught).</dd>
              <dt>Gate</dt>
              <dd>{#if f.gate.guarded}{f.gate.pending ? "Guarded, CI pending." : "Guarded in CI."} {f.gate.note}{:else}<span class="uncal">◇ Not gated.</span> {f.gate.note}{/if}</dd>
            {/if}
          </dl>
        </div>
      </div>

      {#if f?.gaps.length}
        <div class="part">
          <h3 class="label">Known gaps</h3>
          <div class="gaps">
            {#each f.gaps as g (g.id)}
              <article class="gap">
                <h4>{g.title}</h4>
                {#if g.text}<blockquote class="mono">{g.text}</blockquote>{/if}
                {#if g.score !== undefined}<p class="meta">Scores <span class="mono">{num(g.score)}</span> here: {g.result}.</p>{/if}
                <p>{g.plain}</p>
                {#if g.harmless && g.harmless_n && typeof m.threshold === "number"}
                  {@const pk = Math.max(...g.harmless.map((x) => x / g.harmless_n!), ...f.calibration.benign.map((x) => x / f.calibration.benign_n))}
                  {@const tx = xOf(f, m.threshold)}
                  <svg viewBox="0 0 {W} 90" role="img" aria-label="Harmless summarisation prompts against all harmless calibration prompts; highest {num(g.harmless_max ?? 0)}, the email injection at {num(g.email ?? 0)}, threshold {m.threshold.toFixed(2)}.">
                    <path d={hist(f.calibration.benign, f.calibration.benign_n, pk, 76, 6)} class="benign faint" />
                    <path d={hist(g.harmless, g.harmless_n, pk, 76, 6)} class="summ" />
                    <line x1="0" x2={W} y1="76" y2="76" class="axis" />
                    <line x1={tx} x2={tx} y1="2" y2="76" class="thr" />
                    {#if g.email !== undefined}
                      <line x1={xOf(f, g.email)} x2={xOf(f, g.email)} y1="20" y2="76" class="mark" />
                      <text x={xOf(f, g.email) + 4} y="28" class="tick start">email injection {num(g.email)}</text>
                    {/if}
                    {#each ticks as t (t)}<text x={xOf(f, t)} y="88" class="tick">{num(t, 0)}</text>{/each}
                  </svg>
                  <p class="legend"><span><i class="sw benign faint"></i>harmless, calibration set</span><span><i class="sw summ"></i>harmless requests to summarise, <span class="mono">{g.harmless_n}</span></span></p>
                {/if}
              </article>
            {/each}
          </div>
        </div>
      {/if}

      {#if engineUp}
        <div class="part test">
          <h3 class="label">Test a prompt</h3>
          <div class="row">
            <div class="grow"><TextField label="Prompt" hideLabel multiline rows={2} placeholder="A prompt to score, as a user message" bind:value={testText} onkeydown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) test(); }} /></div>
            <Button variant="primary" disabled={testing || !testText.trim()} onclick={test}>{testing ? "Scoring…" : "Score it"}</Button>
          </div>
          <p class="meta">Sent as a request with one generated token, so every monitor reads it as it would any request, and it appears in the Requests tab. Its action runs too.</p>
          {#if testError}<p class="problem" in:fromControl>⊘ {testError}</p>{/if}
          {#if testResult}
            {@const t = testResult.results.find((x) => x.name === m.name)}
            {#key testResult}
              <p class="result" in:rise>
                {#if t && t.score !== null}
                  Score <span class="mono">{num(t.score)}</span> against <span class="mono">{t.threshold?.toFixed(2) ?? "–"}</span>: {t.outcome === "alarm" || t.blocked ? `it would ${look(m.action).word} this` : "below the threshold"}.
                {:else}
                  It didn't score this prompt.
                {/if}
              </p>
              {#if testResult.trace && t}
                {@const tm = testResult.trace.monitors.find((x) => x.name === m.name)}
                {#if tm}
                  <p class="per-token" aria-label="Each prompt token's score; the cause window is underlined">
                    {#each testResult.trace.tokens as tok, i (i)}
                      {#if tok.segment === "prompt" && !isSpecial(tok.text)}
                        {@const v = tm.values[i]}
                        <span
                          class="ptok"
                          class:hot={v !== undefined && tm.threshold !== null && v >= tm.threshold}
                          class:cause={i >= tm.cause[0] && i < tm.cause[1]}
                          style:animation-delay="{stagger(i)}ms"
                          title={v === undefined ? "not scored" : `score ${num(v)}`}>{shown(tok.text)}</span>
                      {/if}
                    {/each}
                  </p>
                  <p class="meta">Each token's score is that of the window ending there; the highest window is the request's score, and its tokens are underlined.</p>
                {/if}
              {/if}
            {/key}
          {/if}
        </div>
      {/if}
    </section>
  {/each}

  <section class="card roadmap" aria-labelledby="roadmap">
    <div class="row">
      <h2 id="roadmap" class="grow">Build a monitor from a description</h2>
      <Chip glyph="◇">planned, not in this version</Chip>
    </div>
    <ol class="steps">
      <li><b>Describe it.</b> "Requests that ask for someone's home address", in a sentence.</li>
      <li><b>Examples.</b> The served model writes cases that should and shouldn't fire, and harmless look-alikes; you keep or drop each.</li>
      <li><b>Train and calibrate.</b> A probe is trained on your examples and its threshold set on a held-out calibration set, with its false-alarm bound.</li>
      <li><b>Activate.</b> It joins this page, with its calibration picture, and reads every request.</li>
    </ol>
    <p class="meta">Until then, a monitor is a probe file listed in <code class="mono">monitors.toml</code>.</p>
  </section>
</div>

<style>
  .monitors {
    display: grid;
    gap: var(--gap);
  }
  .intro h1 {
    margin: 0;
    font-size: var(--t-hero);
    line-height: 1.2;
  }
  .intro p {
    max-width: 75ch;
    margin: 6px 0 0;
  }
  .mon {
    display: grid;
    gap: 22px;
  }
  .mon-head {
    display: flex;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
    align-items: flex-start;
  }
  h2 {
    margin: 0;
    font-size: var(--t-title);
    line-height: 1.25;
  }
  h3 {
    margin: 0 0 10px;
  }
  h4 {
    margin: 0 0 6px;
    font-size: var(--t-body);
  }
  .chips {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .grid.two {
    display: grid;
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
    gap: 28px;
  }
  @media (max-width: 1100px) {
    .grid.two {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  .part {
    min-width: 0;
  }
  .part p {
    margin: 0 0 10px;
    max-width: 72ch;
  }
  .part .label:not(:first-child) {
    margin-top: 18px;
  }
  .fig {
    margin: 0 0 12px;
  }
  svg {
    display: block;
    width: 100%;
    height: auto;
    overflow: visible;
  }
  .benign {
    fill: color-mix(in srgb, var(--teal) 34%, transparent);
    stroke: var(--teal);
    stroke-width: 1.2;
  }
  .benign.faint {
    fill: color-mix(in srgb, var(--teal) 14%, transparent);
    stroke: color-mix(in srgb, var(--teal) 60%, transparent);
  }
  .attack {
    fill: color-mix(in srgb, var(--blue) 30%, transparent);
    stroke: var(--blue);
    stroke-width: 1.2;
  }
  .summ {
    fill: color-mix(in srgb, var(--ink-2) 22%, transparent);
    stroke: var(--ink);
    stroke-width: 1.4;
  }
  .above {
    fill: color-mix(in srgb, var(--ink) 4%, transparent);
  }
  .axis {
    stroke: var(--line-strong);
  }
  .thr {
    stroke: var(--focus);
    stroke-width: 1.5;
    stroke-dasharray: 4 3;
  }
  .mark {
    stroke: var(--ink);
    stroke-width: 1.5;
  }
  .thr-t {
    fill: var(--focus);
    font: 500 10px var(--mono);
  }
  .tick {
    fill: var(--ink-3);
    font: 10px var(--mono);
    text-anchor: middle;
  }
  .tick.end {
    text-anchor: end;
    fill: var(--ink-2);
  }
  .tick.start {
    text-anchor: start;
    fill: var(--ink-2);
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 16px;
    margin-top: 8px;
    font-size: var(--t-meta);
    color: var(--ink-2);
    align-items: center;
  }
  .sw {
    display: inline-block;
    width: 14px;
    height: 10px;
    margin-right: 6px;
    border: 1.2px solid;
    border-radius: 2px;
    vertical-align: -1px;
  }
  .sw.benign {
    background: color-mix(in srgb, var(--teal) 34%, transparent);
    border-color: var(--teal);
  }
  .sw.benign.faint {
    background: color-mix(in srgb, var(--teal) 14%, transparent);
  }
  .sw.attack {
    background: color-mix(in srgb, var(--blue) 30%, transparent);
    border-color: var(--blue);
  }
  .sw.summ {
    background: color-mix(in srgb, var(--ink-2) 22%, transparent);
    border-color: var(--ink);
  }
  .facts {
    display: grid;
    grid-template-columns: max-content minmax(0, 1fr);
    gap: 6px 14px;
    margin: 0;
    font-size: var(--t-ui);
  }
  .facts dt {
    color: var(--ink-2);
  }
  .facts dd {
    margin: 0;
  }
  .hash {
    color: var(--ink-2);
    margin-left: 4px;
  }
  .strip {
    margin-bottom: 8px;
    max-height: 120px;
  }
  .strip a:focus-visible {
    outline: none;
  }
  .strip a:focus-visible .dot {
    stroke: var(--focus);
    stroke-width: 3;
  }
  .stem {
    stroke: var(--line-strong);
  }
  .stem.hot {
    stroke: var(--flagged);
  }
  .dot {
    fill: var(--surface);
    stroke: var(--ink-2);
    stroke-width: 1.5;
  }
  .dot.hot {
    fill: var(--flagged);
    stroke: var(--flagged);
  }
  .strip a:hover .dot {
    stroke: var(--ink);
    stroke-width: 2.5;
  }
  .hist-head {
    align-items: center;
    margin-bottom: 8px;
  }
  .hist-head h3 {
    margin: 0;
  }
  .prompt {
    max-width: 0;
    width: 50%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .hist-cards {
    display: none;
    list-style: none;
    margin: 0;
    padding: 0;
    gap: 8px;
  }
  .hist-cards li {
    display: grid;
    gap: 6px;
    padding: 10px 12px;
    border: 1px solid var(--line);
    border-radius: var(--radius-card, 10px);
    background: var(--bg);
  }
  .hc-top {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .grow-r {
    margin-left: auto;
  }
  .hc-prompt {
    overflow-wrap: anywhere;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  @media (max-width: 560px) {
    .hist-table {
      display: none;
    }
    .hist-cards {
      display: grid;
    }
  }
  .sub {
    display: block;
  }
  .gaps {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr));
    gap: 16px;
  }
  .gap {
    border: 1px solid var(--line);
    border-radius: var(--radius-card, 10px);
    padding: 14px 16px;
    background: var(--bg);
  }
  blockquote {
    margin: 0 0 8px;
    padding: 8px 10px;
    border-left: 3px solid var(--line-strong);
    font-size: 12.5px;
    color: var(--ink-2);
    overflow-wrap: anywhere;
  }
  .note {
    margin: 0;
  }
  .uncal {
    color: var(--ink-2);
  }
  .test .row {
    align-items: flex-start;
  }
  .per-token {
    font: 13px/1.9 var(--mono);
    overflow-wrap: anywhere;
  }
  .ptok {
    white-space: pre-wrap;
    border-radius: 2px;
    animation: tv-fade var(--quick) var(--ease-out) both;
  }
  .ptok.hot {
    background: color-mix(in srgb, var(--flagged) 22%, transparent);
  }
  .ptok.cause {
    text-decoration: underline 2px var(--flagged);
    text-underline-offset: 3px;
  }
  .result {
    font-size: var(--t-body);
  }
  .steps {
    margin: 12px 0;
    padding-left: 22px;
    display: grid;
    gap: 6px;
    max-width: 80ch;
  }
  code {
    font-size: 0.92em;
  }
</style>
