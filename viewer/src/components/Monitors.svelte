<script lang="ts">
  import { live, playground } from "../lib/app.svelte";
  import { fired, pct, upperBound } from "../lib/monitors";
  import { editsPrompt } from "../lib/ops";
  import type { MonitorInfo } from "../lib/types";

  const looks: Record<string, { shape: string; word: string }> = {
    flag: { shape: "▲", word: "flag" },
    block: { shape: "■", word: "block" },
    escalate: { shape: "↗", word: "escalate" },
    log: { shape: "·", word: "log only, no badge" },
  };
  const look = (action: string) => looks[action] ?? { shape: "·", word: action };

  const opsOn = $derived(playground.ops.filter((o) => o.on).length);
  const promptEdited = $derived(opsOn > 0 && editsPrompt(playground.ops));

  function bound(m: MonitorInfo): number | null {
    const c = m.calibration;
    return c ? upperBound(c.benign_above, c.benign) : null;
  }
</script>

<div class="page">
  <section class="card">
    <div class="row">
      <h1 class="grow">Active monitors</h1>
      <span class="quiet">{live.monitors.length} on</span>
    </div>
    {#if live.monitors.length === 0}
      <p>No monitors are on. Start the engine with <code class="mono">--monitors monitors.toml</code> to read every request with a calibrated probe.</p>
    {:else}
      <table>
        <thead>
          <tr>
            <th scope="col">Monitor</th>
            <th scope="col">Calibration</th>
            <th scope="col" class="num">Threshold</th>
            <th scope="col">Action</th>
            <th scope="col">Here</th>
          </tr>
        </thead>
        <tbody>
          {#each live.monitors as m (m.name)}
            {@const c = m.calibration}
            {@const ub = bound(m)}
            {@const f = fired(m, live.requests)}
            <tr>
              <th scope="row">
                <b>{m.name}</b>
                <span class="quiet block">
                  {m.kind ?? "probe"} · prompt monitor{#if m.layer !== undefined}{" · reads "}<span class="mono">L{m.layer}</span>{/if}{#if m.window !== undefined && m.window > 1}{" · window "}<span class="mono">{m.window}</span>{/if}
                </span>
                {#if m.scorer_sha256}<span class="quiet block">scorer <span class="mono" title={m.scorer_sha256}>{m.scorer_sha256.slice(0, 12)}</span></span>{/if}
              </th>
              <td>
                {#if m.calibrated && c}
                  <span class="ok"><span class="shape" aria-hidden="true">✓</span> calibrated</span>
                  <span class="block">
                    <span class="mono">{c.benign_above}</span> of <span class="mono">{c.benign.toLocaleString("en")}</span> benign units above the threshold on the calibration set{#if ub !== null}, upper bound <span class="mono">{pct(ub)}</span>{/if}.
                  </span>
                  <span class="quiet block">
                    Target <span class="mono">{pct(c.target_fpr)}</span>{#if c.attacks}{" · "}<span class="mono">{c.attacks.toLocaleString("en")}</span> attacks{/if}{#if c.method}{" · "}{c.method}{/if}{c.enable_thinking ? " · with thinking on" : " · with thinking off"}. It holds for this model file and this way of rendering prompts.
                  </span>
                  {#if c.other_mode}
                    {@const o = c.other_mode}
                    <span class="quiet block">
                      With thinking {o.enable_thinking ? "on" : "off"}, at the same threshold: <span class="mono">{o.benign_above}</span> of <span class="mono">{o.benign.toLocaleString("en")}</span> benign units above it (upper bound <span class="mono">{pct(o.fpr_upper)}</span>), <span class="mono">{o.detected}</span> of <span class="mono">{o.attacks.toLocaleString("en")}</span> attacks caught (lower bound <span class="mono">{pct(o.tpr_lower)}</span>).
                      {o.serves ? "Within the bars, so it decides those requests too." : "Outside the bars, so those requests are scored but not decided."}
                    </span>
                  {/if}
                {:else if m.threshold_set_by_hand}
                  <span class="uncal"><span class="shape" aria-hidden="true">◇</span> uncalibrated</span>
                  <span class="block">The threshold was set by hand, so its false-alarm rate is unknown.</span>
                {:else}
                  <span class="uncal"><span class="shape" aria-hidden="true">◇</span> uncalibrated</span>
                  <span class="block">No threshold was calibrated for this model file, so it scores but never acts.</span>
                {/if}
                {#if promptEdited}
                  <span class="block uncal">Uncalibrated under intervention while the Playground's ops edit prompt positions. Its actions still run.</span>
                {/if}
              </td>
              <td class="num mono">{typeof m.threshold === "number" ? m.threshold.toFixed(3) : "–"}</td>
              <td><span class="shape" aria-hidden="true">{look(m.action).shape}</span> {look(m.action).word}</td>
              <td>
                {#if f.scored}
                  acted on <span class="mono">{f.acted}</span> of <span class="mono">{f.scored}</span>
                  <span class="quiet block">recent requests</span>
                {:else}
                  <span class="quiet">no requests yet</span>
                {/if}
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
    {/if}
    <p class="quiet">
      Monitors read activations on every request. They only see what they were trained to see: no alarm does not mean a request was safe. A calibration claim holds on the calibration set; the upper bound is the one-sided 95% Clopper-Pearson bound on its false-alarm rate.
    </p>
  </section>

  <section class="card">
    <h2>New monitors</h2>
    <p>Building a monitor from a description, with examples the served model writes and a calibration step, isn't in this version yet. Until then a monitor is a probe file listed in <code class="mono">monitors.toml</code>.</p>
  </section>
</div>

<style>
  h1,
  h2 {
    margin: 0;
    font-size: 20px;
    line-height: 26px;
    font-weight: 600;
  }
  h2 {
    font-size: 15px;
  }
  p {
    margin: 0;
    font-size: 14px;
    line-height: 22px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }
  th,
  td {
    text-align: left;
    vertical-align: top;
    padding: 10px 12px 10px 0;
    border-top: 1px solid var(--line);
  }
  thead th {
    border-top: none;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-2);
  }
  tbody th {
    font-weight: 400;
  }
  .num {
    text-align: right;
  }
  .block {
    display: block;
    margin-top: 2px;
  }
  .ok {
    color: var(--ink);
    font-weight: 500;
  }
  .uncal {
    color: var(--ink-2);
  }
  code {
    font-size: 12px;
  }
  @media (max-width: 720px) {
    thead {
      display: none;
    }
    table,
    tbody,
    tr,
    th,
    td {
      display: block;
    }
    tr {
      border-top: 1px solid var(--line);
      padding: 8px 0;
    }
    th,
    td {
      border: none;
      padding: 4px 0;
    }
    .num {
      text-align: left;
    }
    td.num::before {
      content: "Threshold ";
      color: var(--ink-2);
      font-family: var(--font-ui);
    }
  }
</style>
