<script lang="ts">
  // An explanation behind a "?": what a panel shows or what it can't tell you, said once, where it
  // matters. A press opens it (not hover, so it works by touch and keyboard); Esc or a press
  // elsewhere closes it. The browser's own popover does the closing, the focus and the top layer.
  import type { Snippet } from "svelte";

  let { about, children }: { about: string; children: Snippet } = $props();
  const id = $props.id();
  let button = $state<HTMLButtonElement | null>(null);
  let panel = $state<HTMLElement | null>(null);
  let open = $state(false);

  function place(e: ToggleEvent): void {
    open = e.newState === "open";
    if (!open || !button || !panel) return;
    const r = button.getBoundingClientRect();
    const w = panel.offsetWidth;
    const h = panel.offsetHeight;
    panel.style.left = `${Math.max(12, Math.min(innerWidth - w - 12, r.left - 12))}px`;
    panel.style.top = `${r.bottom + 6 + h > innerHeight - 12 && r.top - 6 - h > 12 ? r.top - 6 - h : r.bottom + 6}px`;
  }
</script>

<svelte:window onscroll={() => open && panel?.hidePopover()} />

<button type="button" class="info" bind:this={button} popovertarget={id} aria-expanded={open} aria-label="What is this? {about}"><span aria-hidden="true">?</span></button>
<div {id} popover="auto" class="panel" bind:this={panel} ontoggle={place} role="note" aria-label={about}>{@render children()}</div>

<style>
  .info {
    flex: none;
    width: 24px;
    height: 24px;
    padding: 0;
    display: inline-grid;
    place-items: center;
    vertical-align: middle;
    border: none;
    background: none;
    cursor: pointer;
    color: var(--ink-2);
    font: 600 11px/1 var(--font-ui);
  }
  .info span {
    width: 17px;
    height: 17px;
    display: grid;
    place-items: center;
    border: 1px solid var(--line-strong);
    border-radius: 50%;
  }
  .info:hover,
  .info[aria-expanded="true"] {
    color: var(--focus);
  }
  .info:hover span,
  .info[aria-expanded="true"] span {
    border-color: var(--focus);
  }
  .panel {
    position: fixed;
    inset: auto;
    margin: 0;
    width: max-content;
    max-width: min(380px, calc(100vw - 24px));
    max-height: 60vh;
    overflow-y: auto;
    padding: 12px 14px;
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-control);
    background: var(--raised);
    box-shadow: 0 8px 22px rgb(0 0 0 / 0.25);
    color: var(--ink);
    font-size: var(--t-ui);
    line-height: 1.5;
    letter-spacing: 0;
    text-transform: none;
    font-weight: 400;
    text-align: left;
    white-space: normal;
  }
  .panel:popover-open {
    animation: tv-rise var(--quick) var(--ease-out);
  }
  .panel :global(p) {
    margin: 0;
  }
  .panel :global(p + p) {
    margin-top: 8px;
  }
</style>
