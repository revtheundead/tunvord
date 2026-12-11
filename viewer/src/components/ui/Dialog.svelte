<script lang="ts">
  // A modal dialog on the native <dialog>: focus is held inside, Esc closes it, and focus goes back
  // to what opened it. It rises 4 px as it fades in (standard); the scrim fades to 50% (standard,
  // linear). Reduced motion: it appears.
  import type { Snippet } from "svelte";

  let { open = $bindable(false), title, children, actions, width = "460px" }: { open?: boolean; title: string; children: Snippet; actions?: Snippet; width?: string } = $props();
  const id = $props.id();
  let dialog = $state<HTMLDialogElement | null>(null);

  $effect(() => {
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    else if (!open && dialog.open) dialog.close();
  });
</script>

<dialog bind:this={dialog} aria-labelledby="{id}-title" style:--w={width} onclose={() => (open = false)}>
  <div class="head">
    <h2 id="{id}-title">{title}</h2>
    <button class="btn quiet small icon" type="button" aria-label="Close" onclick={() => (open = false)}>✕</button>
  </div>
  <div class="body">{@render children()}</div>
  {#if actions}<div class="actions">{@render actions()}</div>{/if}
</dialog>

<style>
  dialog {
    width: min(var(--w), calc(100vw - 32px));
    padding: 0;
    background: var(--raised);
    color: var(--ink);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-panel);
    box-shadow: 0 18px 48px rgb(0 0 0 / 0.35);
  }
  dialog[open] {
    animation: tv-rise var(--standard) var(--ease-out);
  }
  dialog[open]::backdrop {
    animation: tv-fade var(--standard) linear;
  }
  dialog::backdrop {
    background: rgb(0 0 0 / 0.5);
  }
  .head {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 14px 14px 0 20px;
  }
  h2 {
    flex: 1;
    margin: 0;
    font-size: var(--t-body);
    font-weight: 600;
  }
  .body {
    padding: 10px 20px 16px;
    font-size: var(--t-ui);
  }
  .actions {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
    padding: 12px 20px 16px;
    border-top: 1px solid var(--line);
  }
  @media (prefers-reduced-motion: reduce) {
    dialog[open],
    dialog[open]::backdrop {
      animation: none;
    }
  }
</style>
