<script lang="ts" generics="T extends string">
  // Tabs inside a view: ink plus a 2 px accent rule that slides from the old tab to the new one
  // (standard, ease-out); the panel crossfades (quick). ← → Home End move and choose.
  import { tick, type Snippet } from "svelte";
  import { swap } from "../../lib/motion";

  let {
    value = $bindable(),
    tabs,
    label,
    panel,
    onchange,
  }: { value: T; tabs: { value: T; label: string; count?: number }[]; label: string; panel: Snippet<[T]>; onchange?: (value: T) => void } = $props();
  const id = $props.id();
  let list = $state<HTMLElement | null>(null);
  let rule = $state({ x: 0, w: 0, ready: false });

  function measure(): void {
    const el = list?.querySelector<HTMLElement>('[aria-selected="true"]');
    if (el) rule = { x: el.offsetLeft, w: el.offsetWidth, ready: true };
  }
  $effect(() => {
    void value;
    void tick().then(measure);
  });
  $effect(() => {
    if (!list) return;
    const ro = new ResizeObserver(measure);
    ro.observe(list);
    return () => ro.disconnect();
  });
  function pick(v: T): void {
    if (v === value) return;
    value = v;
    onchange?.(v);
  }
  function keys(e: KeyboardEvent): void {
    const i = tabs.findIndex((t) => t.value === value);
    let n = -1;
    if (e.key === "ArrowRight") n = (i + 1) % tabs.length;
    else if (e.key === "ArrowLeft") n = (i - 1 + tabs.length) % tabs.length;
    else if (e.key === "Home") n = 0;
    else if (e.key === "End") n = tabs.length - 1;
    if (n < 0) return;
    e.preventDefault();
    pick(tabs[n]!.value);
    void tick().then(() => list?.querySelector<HTMLElement>('[aria-selected="true"]')?.focus());
  }
</script>

<div class="tabs">
  <div class="list" role="tablist" aria-label={label} bind:this={list} tabindex="-1" onkeydown={keys}>
    {#each tabs as t (t.value)}
      <button
        type="button"
        role="tab"
        id="{id}-t-{t.value}"
        aria-selected={t.value === value}
        aria-controls="{id}-p"
        tabindex={t.value === value ? 0 : -1}
        onclick={() => pick(t.value)}>{t.label}{#if t.count !== undefined}<span class="count mono">{t.count}</span>{/if}</button>
    {/each}
    <span class="rule" class:ready={rule.ready} style:transform="translateX({rule.x}px) scaleX({rule.w / 100})" aria-hidden="true"></span>
  </div>
  {#key value}
    <div class="panel" role="tabpanel" id="{id}-p" aria-labelledby="{id}-t-{value}" tabindex="0" in:swap>
      {@render panel(value)}
    </div>
  {/key}
</div>

<style>
  .tabs {
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-width: 0;
  }
  .list {
    position: relative;
    display: flex;
    gap: 2px;
    border-bottom: 1px solid var(--line);
    overflow-x: auto;
  }
  .list:focus {
    outline: none;
  }
  button {
    font: inherit;
    font-size: var(--t-ui);
    height: 36px;
    padding: 0 12px;
    border: none;
    background: transparent;
    color: var(--ink-2);
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
    transition: color var(--quick) var(--ease-out);
  }
  button:hover {
    color: var(--ink);
  }
  button[aria-selected="true"] {
    color: var(--ink);
    font-weight: 500;
  }
  button:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: -2px;
  }
  .count {
    font-size: 11.5px;
    padding: 0 5px;
    border-radius: 8px;
    background: var(--raised);
    color: var(--ink-2);
  }
  .rule {
    position: absolute;
    left: 0;
    bottom: -1px;
    width: 100px;
    height: 2px;
    transform-origin: 0 0;
    background: var(--accent);
    opacity: 0;
  }
  .rule.ready {
    opacity: 1;
    transition: transform var(--standard) var(--ease-out);
  }
  .panel {
    min-width: 0;
  }
  .panel:focus {
    outline: none;
  }
  .panel:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 4px;
  }
</style>
