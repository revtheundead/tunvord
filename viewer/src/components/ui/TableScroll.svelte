<script lang="ts">
  // A table that scrolls on its own, with the head kept in view. The region takes focus so it can
  // be scrolled from the keyboard (axe scrollable-region-focusable).
  import type { Snippet } from "svelte";
  let { label, maxHeight = "360px", children }: { label: string; maxHeight?: string; children: Snippet } = $props();
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<div class="scroll" role="region" aria-label={label} tabindex="0" style:max-height={maxHeight}>
  {@render children()}
</div>

<style>
  .scroll {
    overflow: auto;
    min-width: 0;
  }
</style>
