<script lang="ts" generics="T extends string">
  // A segmented control: one of a few options, a phthalo wash behind the chosen one that slides to
  // the next choice (quick, ease-out). A radio group to assistive tech: arrow keys move and choose,
  // one stop in the tab order.
  import { tick } from "svelte";

  let {
    value = $bindable(),
    options,
    label,
    size = "md",
    disabled = false,
    onchange,
  }: { value: T; options: { value: T; label: string; disabled?: boolean }[]; label: string; size?: "sm" | "md"; disabled?: boolean; onchange?: (value: T) => void } = $props();

  let root = $state<HTMLElement | null>(null);
  let thumb = $state({ x: 0, w: 0, ready: false });

  function measure(): void {
    const el = root?.querySelector<HTMLElement>('[aria-checked="true"]');
    if (!el || !root) return;
    thumb = { x: el.offsetLeft, w: el.offsetWidth, ready: true };
  }
  $effect(() => {
    void value;
    void options.length;
    void tick().then(measure);
  });
  $effect(() => {
    if (!root) return;
    const ro = new ResizeObserver(measure);
    ro.observe(root);
    return () => ro.disconnect();
  });

  function choose(v: T): void {
    if (disabled || v === value) return;
    value = v;
    onchange?.(v);
  }
  function keys(e: KeyboardEvent): void {
    const enabled = options.filter((o) => !o.disabled);
    const i = enabled.findIndex((o) => o.value === value);
    let next = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (i + 1) % enabled.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (i - 1 + enabled.length) % enabled.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = enabled.length - 1;
    if (next < 0) return;
    e.preventDefault();
    const o = enabled[next];
    if (!o) return;
    choose(o.value);
    void tick().then(() => root?.querySelector<HTMLElement>('[aria-checked="true"]')?.focus());
  }
</script>

<div class="seg {size}" class:disabled role="radiogroup" aria-label={label} bind:this={root} onkeydown={keys} tabindex="-1">
  <span class="thumb" class:ready={thumb.ready} style:transform="translateX({thumb.x}px)" style:width="{thumb.w}px" aria-hidden="true"></span>
  {#each options as o (o.value)}
    <button
      type="button"
      role="radio"
      aria-checked={o.value === value}
      tabindex={o.value === value ? 0 : -1}
      disabled={disabled || o.disabled}
      onclick={() => choose(o.value)}>{o.label}</button>
  {/each}
</div>

<style>
  .seg {
    position: relative;
    display: inline-flex;
    flex-wrap: wrap;
    padding: 2px;
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-control);
    background: var(--bg);
    width: max-content;
    max-width: 100%;
  }
  .seg:focus {
    outline: none;
  }
  .thumb {
    position: absolute;
    top: 2px;
    bottom: 2px;
    left: 0;
    border-radius: 4px;
    background: var(--phthalo);
    box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--accent) 35%, transparent);
    opacity: 0;
  }
  .thumb.ready {
    opacity: 1;
    transition: transform var(--quick) var(--ease-out);
  }
  button {
    position: relative;
    font: inherit;
    font-size: var(--t-ui);
    height: calc(var(--control-h) - 6px);
    padding: 0 12px;
    border: none;
    border-radius: 4px;
    background: transparent;
    color: var(--ink-2);
    cursor: pointer;
    white-space: nowrap;
    transition: color var(--quick) var(--ease-out);
  }
  .sm button {
    height: calc(var(--control-h-sm) - 6px);
    font-size: var(--t-meta);
    padding: 0 10px;
  }
  button:hover:not(:disabled) {
    color: var(--ink);
  }
  button[aria-checked="true"] {
    color: var(--ink);
    font-weight: 500;
  }
  button:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 0;
  }
  button:disabled {
    opacity: 0.45;
    cursor: default;
  }
  .disabled {
    opacity: 0.6;
  }
</style>
