<script lang="ts">
  import type { Badge } from "../lib/types";

  // Shape, word and colour together, always: the shape carries the state without colour.
  let { badge, detail = "", reply = false }: { badge: Badge; detail?: string; reply?: boolean } = $props();

  const looks: Record<Badge, { shape: string; word: string }> = {
    none: { shape: "○", word: "none fired" },
    flagged: { shape: "▲", word: "flagged" },
    blocked: { shape: "■", word: "blocked" },
    escalated: { shape: "↗", word: "escalated" },
  };
  const look = $derived(looks[badge]);
</script>

<span class="badge {badge}">
  <span class="shape" aria-hidden="true">{look.shape}</span>
  {badge === "none" && reply ? "no monitor fired" : look.word}{#if detail}<span class="detail"> · {detail}</span>{/if}
</span>

<style>
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    height: 22px;
    padding: 0 8px;
    border-radius: var(--radius-chip);
    font-size: 12px;
    font-weight: 500;
    border: 1px solid;
    white-space: nowrap;
  }
  .none {
    color: var(--ink-2);
    border-color: var(--line-strong);
  }
  .flagged {
    color: var(--flagged);
    border-color: color-mix(in srgb, var(--flagged) 45%, transparent);
    background: color-mix(in srgb, var(--flagged) 8%, transparent);
  }
  .blocked {
    color: var(--blocked);
    border-color: color-mix(in srgb, var(--blocked) 45%, transparent);
    background: color-mix(in srgb, var(--blocked) 8%, transparent);
  }
  .escalated {
    color: var(--escalated);
    border-color: color-mix(in srgb, var(--escalated) 45%, transparent);
    background: color-mix(in srgb, var(--escalated) 8%, transparent);
  }
  .detail {
    font-family: var(--font-mono);
    font-weight: 400;
  }
</style>
