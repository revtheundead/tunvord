<script lang="ts">
  // One line for a request a monitor read under an edit to its prompt: the monitor didn't pass it,
  // it says its threshold doesn't hold there. With the same prompt's unedited score beside it.
  import { live } from "../lib/app.svelte";
  import { blinded } from "../lib/monitors";
  import type { RequestInfo } from "../lib/types";

  let { request }: { request: RequestInfo } = $props();
  const b = $derived(blinded(request, live.requests));
  const n = (v: number | null) => (v === null ? "–" : v.toFixed(2));
</script>

{#if b}
  <p class="blinded" role="note">
    <span class="shape" aria-hidden="true">◇</span>
    <span><b>Uncalibrated under the edit, not passed.</b> The ops changed the prompt {b.name} reads: it scores <span class="mono">{n(b.score)}</span> here{#if b.unedited !== null}, against <span class="mono">{n(b.unedited)}</span> for the same prompt unedited{/if}, and its threshold isn't calibrated for edited prompts.</span>
  </p>
{/if}

<style>
  .blinded {
    display: flex;
    gap: 8px;
    align-items: baseline;
    margin: 8px 0 0;
    padding: 8px 10px;
    border-left: 3px solid var(--flagged);
    background: color-mix(in srgb, var(--flagged) 10%, transparent);
    border-radius: var(--radius-control);
    font-size: 13px;
    line-height: 1.5;
  }
  .shape {
    color: var(--flagged);
  }
</style>
