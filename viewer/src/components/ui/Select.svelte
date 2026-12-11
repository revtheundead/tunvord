<script lang="ts" generics="T extends string">
  // A select: a button that opens a listbox in a popover. Keys: ↓ ↑ Enter or Space open it; in the
  // list ↓ ↑ Home End move, a letter jumps, Enter or Space chooses, Esc and Tab close. The popover
  // rises 4 px from the button (quick, ease-out).
  import { tick } from "svelte";
  import { leave, rise } from "../../lib/motion";

  let {
    value = $bindable(),
    options,
    label,
    hideLabel = false,
    disabled = false,
    onchange,
  }: { value: T; options: { value: T; label: string; hint?: string; disabled?: boolean }[]; label: string; hideLabel?: boolean; disabled?: boolean; onchange?: (value: T) => void } = $props();

  const id = $props.id();
  let open = $state(false);
  let active = $state(0);
  let button = $state<HTMLButtonElement | null>(null);
  let list = $state<HTMLUListElement | null>(null);
  let above = $state(false);
  const current = $derived(options.find((o) => o.value === value));
  let typed = "";
  let typedAt = 0;

  async function show(): Promise<void> {
    if (disabled) return;
    active = Math.max(0, options.findIndex((o) => o.value === value));
    const r = button?.getBoundingClientRect();
    above = !!r && innerHeight - r.bottom < Math.min(280, options.length * 34 + 16) && r.top > innerHeight - r.bottom;
    open = true;
    await tick();
    list?.focus();
  }
  function hide(focusButton = true): void {
    open = false;
    if (focusButton) button?.focus();
  }
  function choose(i: number): void {
    const o = options[i];
    if (!o || o.disabled) return;
    if (o.value !== value) {
      value = o.value;
      onchange?.(o.value);
    }
    hide();
  }
  function move(by: number, from = active): void {
    let i = from;
    for (let n = 0; n < options.length; n++) {
      i = (i + by + options.length) % options.length;
      if (!options[i]?.disabled) break;
    }
    active = i;
    void tick().then(() => list?.querySelector(`#${CSS.escape(`${id}-o${i}`)}`)?.scrollIntoView({ block: "nearest" }));
  }
  function buttonKeys(e: KeyboardEvent): void {
    if (["ArrowDown", "ArrowUp", "Enter", " "].includes(e.key)) {
      e.preventDefault();
      void show();
    }
  }
  function listKeys(e: KeyboardEvent): void {
    if (e.key === "ArrowDown") move(1);
    else if (e.key === "ArrowUp") move(-1);
    else if (e.key === "Home") move(1, -1);
    else if (e.key === "End") move(-1, options.length);
    else if (e.key === "Enter" || e.key === " ") choose(active);
    else if (e.key === "Escape") {
      e.stopPropagation();
      hide();
    } else if (e.key === "Tab") {
      hide(false);
      return;
    } else if (e.key.length === 1 && /\S/.test(e.key)) {
      typed = Date.now() - typedAt > 600 ? e.key.toLowerCase() : typed + e.key.toLowerCase();
      typedAt = Date.now();
      const i = options.findIndex((o) => !o.disabled && o.label.toLowerCase().startsWith(typed));
      if (i >= 0) move(0, i);
    } else return;
    e.preventDefault();
  }
  function outside(e: PointerEvent): void {
    if (!open) return;
    const t = e.target as Node;
    if (!list?.contains(t) && !button?.contains(t)) hide(false);
  }
</script>

<svelte:window onpointerdown={outside} />

<div class="select">
  <span class="label" class:sr={hideLabel} id="{id}-label">{label}</span>
  <button
    bind:this={button}
    type="button"
    class="trigger"
    aria-haspopup="listbox"
    aria-expanded={open}
    aria-controls={open ? `${id}-list` : undefined}
    aria-labelledby="{id}-label {id}-value"
    {disabled}
    onclick={() => (open ? hide() : void show())}
    onkeydown={buttonKeys}>
    <span id="{id}-value" class="value">{current?.label ?? "Choose…"}</span>
    <svg class="caret" class:flip={open} viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path d="M3 4.5l3 3 3-3" /></svg>
  </button>
  {#if open}
    <ul
      bind:this={list}
      id="{id}-list"
      class="list"
      class:above
      role="listbox"
      tabindex="-1"
      aria-labelledby="{id}-label"
      aria-activedescendant="{id}-o{active}"
      onkeydown={listKeys}
      in:rise={{ y: above ? -4 : 4 }}
      out:leave>
      {#each options as o, i (o.value)}
        <!-- svelte-ignore a11y_click_events_have_key_events -->
        <li
          id="{id}-o{i}"
          role="option"
          aria-selected={o.value === value}
          aria-disabled={o.disabled}
          class:active={i === active}
          onpointerenter={() => !o.disabled && (active = i)}
          onclick={() => choose(i)}>
          <span class="tick" aria-hidden="true">{o.value === value ? "✓" : ""}</span>
          <span class="text">{o.label}{#if o.hint}<span class="hint">{o.hint}</span>{/if}</span>
        </li>
      {/each}
    </ul>
  {/if}
</div>

<style>
  .select {
    position: relative;
    display: inline-flex;
    flex-direction: column;
    gap: 4px;
    min-width: 160px;
  }
  .trigger {
    font: inherit;
    font-size: var(--t-ui);
    height: var(--control-h);
    padding: 0 10px 0 12px;
    display: flex;
    align-items: center;
    gap: 8px;
    justify-content: space-between;
    border-radius: var(--radius-control);
    border: 1px solid var(--line-strong);
    background: var(--bg);
    color: var(--ink);
    cursor: pointer;
    text-align: left;
    transition: border-color var(--quick) var(--ease-out);
  }
  .trigger:hover:not(:disabled) {
    border-color: var(--ink-2);
  }
  .trigger[aria-expanded="true"] {
    border-color: var(--focus);
  }
  .trigger:disabled {
    opacity: 0.45;
    cursor: default;
  }
  .value {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .caret path {
    fill: none;
    stroke: var(--ink-2);
    stroke-width: 1.5;
  }
  .caret {
    transition: transform var(--quick) var(--ease-out);
  }
  .caret.flip {
    transform: rotate(180deg);
  }
  .list {
    position: absolute;
    top: calc(100% + 4px);
    left: 0;
    right: 0;
    min-width: max-content;
    z-index: 30;
    margin: 0;
    padding: 4px;
    list-style: none;
    max-height: 280px;
    overflow-y: auto;
    background: var(--raised);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-control);
    box-shadow: 0 10px 28px rgb(0 0 0 / 0.28);
  }
  .list.above {
    top: auto;
    bottom: calc(100% + 4px);
  }
  .list:focus {
    outline: none;
  }
  .list:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  li {
    display: flex;
    align-items: flex-start;
    gap: 6px;
    min-height: 32px;
    padding: 6px 10px 6px 6px;
    border-radius: 4px;
    font-size: var(--t-ui);
    cursor: pointer;
  }
  li.active {
    background: var(--phthalo);
  }
  li[aria-disabled="true"] {
    opacity: 0.45;
    cursor: default;
  }
  .tick {
    width: 14px;
    color: var(--accent);
    flex: none;
  }
  .text {
    display: flex;
    flex-direction: column;
  }
  .hint {
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
</style>
