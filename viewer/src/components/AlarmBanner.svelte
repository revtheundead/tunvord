<script lang="ts">
  import { go, live } from "../lib/app.svelte";
  import { STANDARD, QUICK, easeOut, easeIn, reduced } from "../lib/motion";
  import type { TransitionConfig } from "svelte/transition";
  import { clientName } from "../lib/format";
  import Button from "./ui/Button.svelte";

  // Tier 1: the one strongest motion in the app. The banner slides out from under the system
  // strip and one slow warm glow plays once, on it and on the request's badge. Reduced motion:
  // it appears, with no glow.
  let dismissed = $state(0);
  const r = $derived(live.alarm && live.alarm.seq !== dismissed ? live.requests.find((x) => x.id === live.alarm!.id) : undefined);
  const m = $derived(r?.monitors.find((x) => x.outcome === "alarm" || x.blocked));
  const word = $derived(r?.badge === "blocked" ? "blocked" : r?.badge === "escalated" ? "escalated" : "flagged");
  const shape = $derived(r?.badge === "blocked" ? "■" : r?.badge === "escalated" ? "↗" : "▲");

  function down(_n: Element): TransitionConfig {
    if (reduced()) return { duration: 0 };
    return { duration: STANDARD, easing: easeOut, css: (t, u) => `transform: translateY(${-u * 100}%); opacity: ${Math.min(1, t * 2)}` };
  }
  function up(_n: Element): TransitionConfig {
    if (reduced()) return { duration: 0 };
    return { duration: QUICK, easing: easeIn, css: (t) => `opacity: ${t}` };
  }
</script>

<div class="clip" aria-live="polite">
  {#if r && live.alarm}
    {#key live.alarm.seq}
      <div class="banner {r.badge}" role="status" in:down out:up>
        <div class="frame inner">
          <span class="shape" aria-hidden="true">{shape}</span>
          <span class="what">
            <strong>{m ? m.name : "A monitor"} {word} a request</strong>
            <span class="meta"> from {clientName(r.user_agent, r.client)}{#if m?.score != null && m.threshold != null}, score <span class="mono">{m.score.toFixed(2)}</span> against <span class="mono">{m.threshold.toFixed(2)}</span>{/if}</span>
          </span>
          <span class="acts">
            <Button size="sm" onclick={() => go("inspect", r.id)}>Inspect it</Button>
            <Button size="sm" variant="quiet" icon aria-label="Dismiss" onclick={() => (dismissed = live.alarm?.seq ?? 0)}>×</Button>
          </span>
        </div>
      </div>
    {/key}
  {/if}
</div>

<style>
  .clip {
    overflow: hidden;
    position: relative;
    z-index: 2;
  }
  .banner {
    position: relative;
    background: color-mix(in srgb, var(--flagged) 14%, var(--surface));
    border-bottom: 1px solid color-mix(in srgb, var(--flagged) 55%, var(--line));
  }
  .banner.blocked {
    background: color-mix(in srgb, var(--blocked) 12%, var(--surface));
    border-bottom-color: color-mix(in srgb, var(--blocked) 55%, var(--line));
  }
  /* The glow: one slow pass of a warm inner light, opacity only. */
  .banner::after {
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    box-shadow: inset 0 0 0 2px var(--flagged), inset 0 0 24px color-mix(in srgb, var(--flagged) 45%, transparent);
    opacity: 0;
    animation: tv-glow var(--slow) linear var(--standard) 1;
  }
  .banner.blocked::after {
    box-shadow: inset 0 0 0 2px var(--blocked), inset 0 0 24px color-mix(in srgb, var(--blocked) 40%, transparent);
  }
  .inner {
    display: flex;
    align-items: center;
    gap: 12px;
    min-height: 44px;
    padding-block: 6px;
    font-size: var(--t-ui);
  }
  .shape {
    color: var(--ink);
    font-size: 14px;
  }
  .what {
    flex: 1;
    min-width: 0;
  }
  .acts {
    display: flex;
    gap: 6px;
    align-items: center;
  }
  @media (prefers-reduced-motion: reduce) {
    .banner::after {
      animation: none;
    }
  }
</style>
