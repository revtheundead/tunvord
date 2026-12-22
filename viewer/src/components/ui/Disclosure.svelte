<script lang="ts">
  // A section that opens and closes: the height grows (standard, ease-out). Reduced motion: it
  // appears.
  import type { Snippet } from "svelte";
  import { grow } from "../../lib/motion";

  // tone "section": a whole folded part of a page. `now` says in a few words what is inside or how
  // it is set, so folding a control never hides its state.
  let { open = $bindable(false), summary, now = "", children, tone = "plain" }: { open?: boolean; summary: Snippet | string; now?: string; children: Snippet; tone?: "plain" | "thinking" | "section" } = $props();
  const id = $props.id();
</script>

<div class="disclosure {tone}">
  <button type="button" class="head" aria-expanded={open} aria-controls={id} onclick={() => (open = !open)}>
    <svg class="chev" class:open viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path d="M4.5 3l3 3-3 3" /></svg>
    {#if typeof summary === "string"}{summary}{:else}{@render summary()}{/if}
    {#if now}<span class="now">{now}</span>{/if}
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
  .section {
    border-top: 1px solid var(--line);
  }
  .section .head {
    width: 100%;
    min-height: 44px;
    gap: 8px;
    text-align: left;
    font-size: var(--t-body);
    font-weight: 500;
    color: var(--ink);
  }
  .section .head:hover {
    color: var(--focus);
  }
  .section .body {
    padding: 4px 0 20px 20px;
  }
  .now {
    margin-left: auto;
    padding-left: 12px;
    font-size: var(--t-meta);
    font-weight: 400;
    color: var(--ink-2);
    text-align: right;
  }
  @media (max-width: 560px) {
    .section .body {
      padding-left: 0;
    }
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
