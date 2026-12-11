<script lang="ts">
  // A checkbox drawn in the theme. The native input stays underneath, visually hidden, so labels,
  // forms, Space and screen readers work as they always do.
  import type { Snippet } from "svelte";

  let {
    checked = $bindable(false),
    disabled = false,
    indeterminate = false,
    label,
    hint,
    onchange,
    children,
  }: { checked?: boolean; disabled?: boolean; indeterminate?: boolean; label?: string; hint?: string; onchange?: (checked: boolean) => void; children?: Snippet } = $props();
  const id = $props.id();
</script>

<label class="check" class:disabled for={id}>
  <input {id} type="checkbox" class="sr" bind:checked {disabled} {indeterminate} aria-describedby={hint ? `${id}-hint` : undefined} onchange={() => onchange?.(checked)} />
  <span class="box" aria-hidden="true">
    <svg viewBox="0 0 12 12" width="12" height="12">
      {#if indeterminate}<path d="M3 6h6" />{:else}<path d="M2.5 6.2l2.3 2.3 4.7-5" />{/if}
    </svg>
  </span>
  <span class="text">
    {#if children}{@render children()}{:else}{label}{/if}
    {#if hint}<span class="hint" id="{id}-hint">{hint}</span>{/if}
  </span>
</label>

<style>
  .check {
    display: inline-flex;
    align-items: flex-start;
    gap: 8px;
    min-height: var(--control-h-sm);
    padding: 4px 0;
    font-size: var(--t-ui);
    color: var(--ink);
    cursor: pointer;
    user-select: none;
  }
  .box {
    flex: none;
    width: 16px;
    height: 16px;
    margin-top: 2px;
    border: 1.5px solid var(--line-strong);
    border-radius: 4px;
    background: var(--bg);
    display: grid;
    place-items: center;
    transition:
      background-color var(--quick) var(--ease-out),
      border-color var(--quick) var(--ease-out);
  }
  svg path {
    fill: none;
    stroke: var(--on-accent-fill);
    stroke-width: 1.8;
    stroke-linecap: round;
    stroke-linejoin: round;
    stroke-dasharray: 12;
    stroke-dashoffset: 12;
    transition: stroke-dashoffset var(--quick) var(--ease-out);
  }
  .check:hover .box {
    border-color: var(--ink-2);
  }
  input:checked + .box,
  input:indeterminate + .box {
    background: var(--accent-fill);
    border-color: var(--accent-fill);
  }
  input:checked + .box path,
  input:indeterminate + .box path {
    stroke-dashoffset: 0;
  }
  input:focus-visible + .box {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .text {
    display: flex;
    flex-direction: column;
    gap: 1px;
  }
  .hint {
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
  .disabled {
    opacity: 0.45;
    cursor: default;
  }
</style>
