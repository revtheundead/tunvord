<script lang="ts">
  // A section that opens and closes: the height grows (standard, ease-out). Reduced motion: it
  // appears.
  import type { Snippet } from "svelte";
  import { grow } from "../../lib/motion";

  let { open = $bindable(false), summary, children, tone = "plain" }: { open?: boolean; summary: Snippet | string; children: Snippet; tone?: "plain" | "thinking" } = $props();
  const id = $props.id();
</script>

<div class="disclosure {tone}">
  <button type="button" class="head" aria-expanded={open} aria-controls={id} onclick={() => (open = !open)}>
    <svg class="chev" class:open viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path d="M4.5 3l3 3-3 3" /></svg>
    {#if typeof summary === "string"}{summary}{:else}{@render summary()}{/if}
  </button>
  {#if open}
    <div {id} class="body" transition:grow>{@render children()}</div>
  {/if}
</div>

<style>
  .head {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    min-height: 28px;
    padding: 0 6px 0 2px;
    border: none;
    border-radius: var(--radius-control);
    background: none;
    font: inherit;
    font-size: var(--t-meta);
    color: var(--ink-2);
    cursor: pointer;
  }
  .head:hover {
    color: var(--ink);
  }
  .chev path {
    fill: none;
    stroke: currentColor;
    stroke-width: 1.6;
  }
  .chev {
    transition: transform var(--quick) var(--ease-out);
  }
  .chev.open {
    transform: rotate(90deg);
  }
  .body {
    padding: 6px 0 2px 18px;
  }
  .thinking .head {
    color: var(--teal);
  }
  .thinking .body {
    border-left: 1px dashed var(--teal);
    margin-left: 7px;
    padding-left: 12px;
    color: var(--ink-2);
  }
</style>
