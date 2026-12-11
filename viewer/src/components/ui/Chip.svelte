<script lang="ts">
  // A chip for states that aren't alarms: edited (◆, blue), uncalibrated (◇, dashed blue), accent
  // and neutral. Alarm states are BadgeChip. With onremove it carries a remove button.
  import type { Snippet } from "svelte";
  let { tone = "neutral", glyph, children, onremove, removeLabel = "Remove" }: { tone?: "neutral" | "edited" | "uncal" | "accent"; glyph?: string; children: Snippet; onremove?: () => void; removeLabel?: string } = $props();
</script>

<span class="chip {tone}">
  {#if glyph}<span class="shape" aria-hidden="true">{glyph}</span>{/if}
  {@render children()}
  {#if onremove}<button type="button" class="x" aria-label={removeLabel} onclick={onremove}>✕</button>{/if}
</span>

<style>
  .x {
    margin: 0 -4px 0 2px;
    width: 18px;
    height: 18px;
    border: none;
    border-radius: 3px;
    background: none;
    color: inherit;
    font-size: 10px;
    cursor: pointer;
  }
  .x:hover {
    background: var(--raised);
  }
</style>
