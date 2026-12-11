<script lang="ts">
  // An on/off switch: a button with role="switch". Space and Enter flip it; the knob slides
  // (quick, ease-out); the word beside it says the state, so colour never works alone.
  let {
    on = $bindable(false),
    label,
    hideLabel = false,
    disabled = false,
    stateWords = true,
    onchange,
  }: { on?: boolean; label: string; hideLabel?: boolean; disabled?: boolean; stateWords?: boolean; onchange?: (on: boolean) => void } = $props();

  function flip(): void {
    if (disabled) return;
    on = !on;
    onchange?.(on);
  }
</script>

<button type="button" class="toggle" class:on role="switch" aria-checked={on} aria-label={hideLabel ? label : undefined} {disabled} onclick={flip}>
  <span class="track" aria-hidden="true"><span class="knob"></span></span>
  {#if !hideLabel}<span class="text">{label}</span>{/if}
  {#if stateWords}<span class="word" aria-hidden="true">{on ? "on" : "off"}</span>{/if}
</button>

<style>
  .toggle {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-height: var(--control-h-sm);
    padding: 0;
    border: none;
    background: none;
    font: inherit;
    font-size: var(--t-ui);
    color: var(--ink);
    cursor: pointer;
  }
  .track {
    position: relative;
    width: 30px;
    height: 18px;
    border-radius: 9px;
    border: 1.5px solid var(--line-strong);
    background: var(--bg);
    transition:
      background-color var(--quick) var(--ease-out),
      border-color var(--quick) var(--ease-out);
  }
  .knob {
    position: absolute;
    top: 2px;
    left: 2px;
    width: 11px;
    height: 11px;
    border-radius: 50%;
    background: var(--ink-2);
    transition:
      transform var(--quick) var(--ease-out),
      background-color var(--quick) var(--ease-out);
  }
  .on .track {
    background: var(--accent-fill);
    border-color: var(--accent-fill);
  }
  .on .knob {
    transform: translateX(12px);
    background: var(--on-accent-fill);
  }
  .toggle:hover:not(:disabled) .track {
    border-color: var(--ink-2);
  }
  .on:hover:not(:disabled) .track {
    border-color: var(--accent);
  }
  .toggle:focus-visible {
    outline: none;
  }
  .toggle:focus-visible .track {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .word {
    min-width: 2ch;
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
  .toggle:disabled {
    opacity: 0.45;
    cursor: default;
  }
</style>
