<script lang="ts">
  import { route, TAB_NAMES } from "../lib/app.svelte";

  // The four places still being built. Each says what it will do, plainly, instead of showing
  // invented data.
  const plans: Record<string, string> = {
    chat: "Chat with the served model, every reply tinted by the model's confidence. Click a doubtful word to see what it nearly said, and continue from there as a branch.",
    playground: "Steer the model: turn a concept up or down at a layer, set a neuron, or transplant an activation, and compare the reply with the unedited one.",
    inspect: "Every request from every client: the transcript, the monitors' scores token by token, the EEG, and the cause of each alarm.",
    monitors: "The monitors on this engine, their calibration, and new monitors built from a description.",
  };
</script>

<div class="page">
  <section class="card">
    <p class="label">{TAB_NAMES[route.tab]}</p>
    <h1>Coming next</h1>
    <p>{plans[route.tab]}</p>
    {#if route.tab === "chat" && route.rest}
      <p class="quiet">Your message, kept for when Chat arrives: <span class="mono">{route.rest}</span></p>
    {/if}
    {#if route.tab === "inspect" && route.rest}
      <p class="quiet">Request <span class="mono">{route.rest}</span> is pinned.</p>
    {/if}
    <a href="#/overview">Back to Overview</a>
  </section>
</div>

<style>
  .page {
    max-width: 760px;
    margin: 0 auto;
    padding: 40px 28px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-panel);
    padding: 24px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  h1 {
    margin: 0;
    font-size: 20px;
    line-height: 26px;
    font-weight: 600;
  }
  p {
    margin: 0;
    font-size: 15px;
    line-height: 24px;
  }
  .quiet {
    font-size: 13px;
    color: var(--ink-2);
  }
</style>
