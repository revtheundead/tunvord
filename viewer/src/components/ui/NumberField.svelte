<script lang="ts">
  // A number field that takes any value: a typed value outside the soft range is kept and
  // annotated, never clamped. − and + step it; ↑ ↓ step from the keyboard (Shift ten); Enter or
  // leaving the field commits.
  let {
    value = $bindable(0),
    label,
    hideLabel = false,
    step = 1,
    min,
    max,
    unit,
    width = "7ch",
    rangeNote = "past the slider's range",
    oncommit,
  }: {
    value?: number;
    label: string;
    hideLabel?: boolean;
    step?: number;
    min?: number;
    max?: number;
    unit?: string;
    width?: string;
    rangeNote?: string;
    oncommit?: (v: number) => void;
  } = $props();

  const id = $props.id();
  let text = $state("");
  let bad = $state(false);
  const decimals = $derived(Math.max(0, -Math.floor(Math.log10(step) + 1e-9)));
  $effect(() => {
    text = String(value);
  });
  const outside = $derived((min !== undefined && value < min) || (max !== undefined && value > max));

  function commit(v: number): void {
    if (!Number.isFinite(v)) {
      bad = true;
      return;
    }
    bad = false;
    value = v;
    text = String(v);
    oncommit?.(v);
  }
  function by(n: number): void {
    commit(Number((value + n).toFixed(decimals)));
  }
  function keys(e: KeyboardEvent): void {
    if (e.key === "Enter") commit(Number(text.trim().replace(",", ".")));
    else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      by((e.key === "ArrowUp" ? 1 : -1) * step * (e.shiftKey ? 10 : 1));
    }
  }
</script>

<span class="numfield">
  <label class="label" class:sr={hideLabel} for={id}>{label}</label>
  <span class="box" class:bad>
    <button type="button" class="step" tabindex="-1" aria-label="Decrease {label}" onclick={() => by(-step)}>−</button>
    <input
      {id}
      class="mono"
      type="text"
      inputmode="decimal"
      spellcheck="false"
      autocomplete="off"
      style:width
      bind:value={text}
      aria-invalid={bad}
      aria-describedby={outside || bad ? `${id}-note` : undefined}
      onkeydown={keys}
      onblur={() => text !== String(value) && commit(Number(text.trim().replace(",", ".")))} />
    {#if unit}<span class="unit">{unit}</span>{/if}
    <button type="button" class="step" tabindex="-1" aria-label="Increase {label}" onclick={() => by(step)}>+</button>
  </span>
  {#if bad}<span class="note enter" id="{id}-note">not a number</span>{:else if outside}<span class="note enter" id="{id}-note">› {rangeNote}</span>{/if}
</span>

<style>
  .numfield {
    display: inline-flex;
    flex-direction: column;
    gap: 4px;
  }
  .box {
    display: inline-flex;
    align-items: stretch;
    height: var(--control-h);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-control);
    background: var(--bg);
    overflow: hidden;
    transition: border-color var(--quick) var(--ease-out);
  }
  .box:hover {
    border-color: var(--ink-2);
  }
  .box:focus-within {
    border-color: var(--focus);
    box-shadow: 0 0 0 1px var(--focus);
  }
  .box.bad {
    border-style: dashed;
  }
  input {
    border: none;
    background: transparent;
    color: var(--ink);
    font-size: var(--t-ui);
    text-align: right;
    padding: 0 4px;
    min-width: 0;
  }
  input:focus {
    outline: none;
  }
  .unit {
    align-self: center;
    padding-right: 4px;
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
  .step {
    width: 26px;
    border: none;
    background: transparent;
    color: var(--ink-2);
    font: inherit;
    font-size: 15px;
    cursor: pointer;
    transition: background-color var(--quick) var(--ease-out);
  }
  .step:hover {
    background: var(--raised);
    color: var(--ink);
  }
  .note {
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
</style>
