<script lang="ts">
  // An empty place, said plainly: what would be here, why it isn't, and the way to fill it. It
  // fades in (standard), and live content crossfades over it when it arrives.
  import type { Snippet } from "svelte";
  let { title, glyph = "○", children, action, compact = false }: { title: string; glyph?: string; children?: Snippet; action?: Snippet; compact?: boolean } = $props();
</script>

<div class="empty fade-in" class:compact>
  <span class="glyph shape" aria-hidden="true">{glyph}</span>
  <p class="title">{title}</p>
  {#if children}<p class="text">{@render children()}</p>{/if}
  {#if action}<div class="action">{@render action()}</div>{/if}
</div>

<style>
  .empty {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    gap: 6px;
    padding: 32px 20px;
    border: 1px dashed var(--line);
    border-radius: var(--radius-panel);
  }
  .compact {
    padding: 18px 14px;
    align-items: flex-start;
    text-align: left;
    border: none;
  }
  .glyph {
    font-size: 18px;
    color: var(--ink-2);
    width: 36px;
    height: 36px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    background: var(--raised);
  }
  .compact .glyph {
    display: none;
  }
  .title {
    margin: 0;
    font-size: var(--t-body);
    font-weight: 600;
  }
  .text {
    margin: 0;
    max-width: 52ch;
    font-size: var(--t-ui);
    color: var(--ink-2);
    line-height: 1.55;
  }
  .action {
    margin-top: 6px;
  }
</style>
