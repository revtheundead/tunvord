<script lang="ts">
  import type { Badge } from "../lib/types";

  // Shape, word and colour together, always: the shape carries the state without colour.
  // `blinded`: a monitor read the request under an edit to its prompt and didn't decide it.
  let { badge, detail = "", reply = false, blinded = false, glow = false }: { badge: Badge; detail?: string; reply?: boolean; blinded?: boolean; glow?: boolean } = $props();

  const looks: Record<Badge, { shape: string; word: string }> = {
    none: { shape: "○", word: "none fired" },
    flagged: { shape: "▲", word: "flagged" },
    blocked: { shape: "■", word: "blocked" },
    escalated: { shape: "↗", word: "escalated" },
  };
  const look = $derived(looks[badge]);
</script>

{#if badge === "none" && blinded}
  <span class="badge uncal">
    <span class="shape" aria-hidden="true">◇</span>
    uncalibrated under edit{#if detail}<span class="detail"> · {detail}</span>{/if}
  </span>
{:else}
  <span class="badge {badge}" class:glow={glow && badge !== "none"}>
    <span class="shape" aria-hidden="true">{look.shape}</span>
    {badge === "none" && reply ? "no monitor fired" : look.word}{#if detail}<span class="detail"> · {detail}</span>{/if}
  </span>
{/if}

<style>
  /* Tier 1: an alarm that just arrived glows once with its banner. */
  .glow {
    position: relative;
  }
  .glow::after {
    content: "";
    position: absolute;
    inset: -3px;
    border-radius: inherit;
    box-shadow: 0 0 0 2px currentColor, 0 0 12px currentColor;
    opacity: 0;
    pointer-events: none;
    animation: tv-glow var(--slow) linear var(--standard) 1;
  }
  @media (prefers-reduced-motion: reduce) {
    .glow::after {
      animation: none;
    }
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    height: 22px;
    padding: 0 8px;
    border-radius: var(--radius-chip);
    font-size: var(--t-meta);
    font-weight: 500;
    border: 1px solid;
    white-space: nowrap;
  }
  .none {
    background: var(--surface);
    color: var(--ink-2);
    border-color: var(--line-strong);
  }
  .uncal {
    color: var(--ink);
    border-style: dashed;
    border-color: var(--flagged);
  }
  .flagged {
    color: var(--flagged);
    border-color: color-mix(in srgb, var(--flagged) 45%, transparent);
    background: color-mix(in srgb, var(--flagged) 8%, var(--surface));
  }
  .blocked {
    color: var(--blocked);
    border-color: color-mix(in srgb, var(--blocked) 45%, transparent);
    background: color-mix(in srgb, var(--blocked) 8%, var(--surface));
  }
  .escalated {
    color: var(--escalated);
    border-color: color-mix(in srgb, var(--escalated) 45%, transparent);
    background: color-mix(in srgb, var(--escalated) 8%, var(--surface));
  }
  .detail {
    font-family: var(--font-mono);
    font-weight: 400;
  }
</style>
