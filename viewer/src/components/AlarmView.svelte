<script lang="ts">
  // Why a monitor fired: the score against its threshold, whether that threshold is calibrated,
  // what the monitor did, and the cause: the window of tokens with the highest mean value, each
  // token with its own term. The terms show which tokens the probe weighted, not why the model
  // represented them that way.
  import { shown, type Trace, valueAt } from "../lib/inspect";
  import type { MonitorResult, RequestInfo } from "../lib/types";
  import { live } from "../lib/app.svelte";

  let { request, trace, pick }: { request: RequestInfo; trace: Trace; pick: (position: number) => void } = $props();

  const fired = $derived(request.monitors.filter((m) => m.action !== null));
  // Long causes show their first tokens until asked.
  const SHOWN = 12;
  let all = $state(new Set<string>());

  function causeTerms(m: MonitorResult): { position: number; text: string; value: number }[] {
    const t = trace.monitors.find((x) => x.name === m.name);
    if (!t) return [];
    const out = [];
    for (let p = t.cause[0]; p < t.cause[1]; p++) {
      const v = valueAt(t, p);
      if (v !== null) out.push({ position: p, text: trace.tokens[p]?.text ?? "", value: v });
    }
    return out;
  }
  function calibration(m: MonitorResult): string {
    const info = live.monitors.find((x) => x.name === m.name);
    if (!m.calibrated) {
      return "Its threshold isn't calibrated for this request, so the score says nothing about how often it fires on harmless text here.";
    }
    return info?.calibrated
      ? "Its threshold was calibrated on held-out harmless prompts for this model file and this way of rendering the prompt."
      : "Its threshold was set by hand in the policy.";
  }
  const did: Record<string, string> = { flag: "flagged the request", block: "blocked the reply", escalate: "asked the judge", notify: "notified viewers" };
</script>

{#each fired as m (m.name)}
  {@const terms = causeTerms(m)}
  {@const top = Math.max(...terms.map((t) => Math.abs(t.value)), 1e-6)}
  <section class="card alarm" aria-label="Alarm: {m.name}">
    <p class="label">Alarm · {m.name}</p>
    <p>
      <b>{m.name}</b> {did[m.action ?? ""] ?? m.action}: score <span class="mono">{m.score?.toFixed(3) ?? "–"}</span>{#if m.threshold !== null}{" against a threshold of "}<span class="mono">{m.threshold.toFixed(3)}</span>{/if}.
    </p>
    <p class="quiet">{calibration(m)}</p>
    {#if m.cause_text}
      <p>The cause: <span class="cause">{m.cause_text}</span></p>
    {/if}
    {#if terms.length}
      <ol class="terms">
        {#each all.has(m.name) ? terms : terms.slice(0, SHOWN) as t (t.position)}
          <li>
            <button class="term" onclick={() => pick(t.position)} aria-label="Token {t.position}, {shown(t.text)}, term {t.value.toFixed(3)}">
              <span class="mono tok">{shown(t.text)}</span>
              <span class="bar" style:width="{(Math.abs(t.value) / top) * 100}%" class:neg={t.value < 0}></span>
              <span class="mono val">{t.value.toFixed(3)}</span>
            </button>
          </li>
        {/each}
      </ol>
      {#if terms.length > SHOWN && !all.has(m.name)}
        <button class="btn small" onclick={() => (all = new Set([...all, m.name]))}>Show all {terms.length} tokens of the cause</button>
      {/if}
      <p class="quiet">
        Each token's own term, w·h + b, at layer <span class="mono">L{trace.monitors.find((x) => x.name === m.name)?.layer ?? "?"}</span>. The score is their mean. It shows which tokens the probe weighted, not why the model represented them that way.
      </p>
    {/if}
  </section>
{/each}

<style>
  .alarm {
    border-color: var(--flagged);
  }
  .alarm p {
    margin: 0;
  }
  .cause {
    background: color-mix(in srgb, var(--flagged) 24%, transparent);
    text-decoration: underline;
    text-decoration-color: var(--flagged);
  }
  .terms {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .term {
    display: grid;
    grid-template-columns: minmax(80px, 160px) minmax(0, 1fr) 64px;
    align-items: center;
    gap: 10px;
    width: 100%;
    min-height: 28px;
    background: none;
    border: none;
    padding: 0 4px;
    color: var(--ink);
    font: inherit;
    font-size: 13px;
    text-align: left;
    cursor: pointer;
    border-radius: var(--radius-control);
  }
  .term:hover {
    background: var(--raised);
  }
  .tok {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: pre;
  }
  .bar {
    height: 8px;
    background: var(--flagged);
    border-radius: 2px;
  }
  .bar.neg {
    background: var(--line-strong);
  }
  .val {
    text-align: right;
    color: var(--ink-2);
  }
</style>
