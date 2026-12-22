<script lang="ts">
  // Why a monitor fired: the score against its threshold, whether that threshold is calibrated,
  // what the monitor did, and the cause: the window of tokens with the highest mean value, each
  // token with its own term. The terms show which tokens the probe weighted, not why the model
  // represented them that way.
  import { shown, type Trace, valueAt } from "../lib/trace";
  import type { MonitorResult, RequestInfo } from "../lib/types";
  import { live } from "../lib/app.svelte";
  import Disclosure from "./ui/Disclosure.svelte";
  import Info from "./ui/Info.svelte";
  import Segmented from "./ui/Segmented.svelte";
  import { glide } from "../lib/motion";

  let { request, trace, pick }: { request: RequestInfo; trace: Trace; pick: (position: number) => void } = $props();

  const fired = $derived(request.monitors.filter((m) => m.action !== null));
  // Long causes show their first tokens until asked.
  const SHOWN = 12;
  let all = $state(new Set<string>());
  // The largest contributors first by default; "In order" lists the cause as it reads.
  let order = $state<"contribution" | "position">("contribution");
  function arranged(terms: { position: number; text: string; value: number }[]) {
    return order === "position" ? terms : [...terms].sort((a, b) => b.value - a.value || a.position - b.position);
  }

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
</script>

{#each fired as m (m.name)}
  {@const terms = causeTerms(m)}
  {@const top = Math.max(...terms.map((t) => Math.abs(t.value)), 1e-6)}
  <section class="alarm" aria-label="Alarm: {m.name}">
    <p class="why">
      {#if m.cause_text}Because of <span class="cause">{m.cause_text}</span>{/if}
    </p>
    <p class="meta score">
      {m.name} scored <span class="mono">{m.score?.toFixed(2) ?? "–"}</span>{#if m.threshold !== null}{" against a threshold of "}<span class="mono">{m.threshold.toFixed(2)}</span>{/if}.
      <Info about="This score">
        <p>{calibration(m)}</p>
        <p>The score is the mean of each cause token's own term, w·h + b, at layer <span class="mono">L{trace.monitors.find((x) => x.name === m.name)?.layer ?? "?"}</span>. It shows which tokens the probe weighted, not why the model represented them that way.</p>
      </Info>
    </p>
    {#if terms.length}
      <Disclosure summary="Which words counted most" >
        <Segmented label="Order of the terms" size="sm" bind:value={order} options={[{ value: "contribution", label: "Largest first" }, { value: "position", label: "In order" }]} />
        <ol class="terms">
          {#each all.has(m.name) ? arranged(terms) : arranged(terms).slice(0, SHOWN) as t, k (t.position)}
            <li animate:glide>
              <button class="term" onclick={() => pick(t.position)}>
                <span class="mono rank" title={order === "contribution" ? "rank" : "the token's position"}>{order === "contribution" ? k + 1 : t.position}</span>
                <span class="mono tok"><span class="sr">token {t.position}, </span>{shown(t.text)}</span>
                <span class="bar" style:width="{(Math.abs(t.value) / top) * 100}%" class:neg={t.value < 0}></span>
                <span class="mono val">{t.value.toFixed(3)}</span>
              </button>
            </li>
          {/each}
        </ol>
        {#if terms.length > SHOWN && !all.has(m.name)}
          <button class="btn small" onclick={() => (all = new Set([...all, m.name]))}>Show all {terms.length} tokens of the cause</button>
        {/if}
      </Disclosure>
    {/if}
  </section>
{/each}

<style>
  .alarm {
    display: grid;
    gap: 6px;
    padding-left: 14px;
    border-left: 3px solid var(--flagged);
    font-size: var(--t-read);
    line-height: 1.6;
  }
  .alarm p {
    margin: 0;
  }
  /* A long cause is marked in full in the transcript below. */
  .why {
    display: -webkit-box;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 3;
    line-clamp: 3;
    overflow: hidden;
  }
  .cause {
    background: color-mix(in srgb, var(--flagged) 24%, transparent);
    text-decoration: underline;
    text-decoration-color: var(--flagged);
  }
  .terms {
    list-style: none;
    margin: 10px 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .term {
    display: grid;
    grid-template-columns: 28px minmax(70px, 140px) minmax(0, 1fr) 64px;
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
  .rank {
    color: var(--ink-2);
    font-size: 11.5px;
    text-align: right;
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
