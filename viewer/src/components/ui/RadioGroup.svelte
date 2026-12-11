<script lang="ts" generics="T extends string">
  // A set of radio buttons drawn in the theme, on native inputs that stay underneath: arrow keys
  // move and choose, Tab enters and leaves the group, as browsers do for radios.
  let {
    value = $bindable(),
    options,
    label,
    name,
    disabled = false,
    onchange,
  }: { value: T; options: { value: T; label: string; hint?: string; disabled?: boolean }[]; label: string; name?: string; disabled?: boolean; onchange?: (value: T) => void } = $props();
  const id = $props.id();
  const group = $derived(name ?? id);
</script>

<fieldset class="radios" {disabled}>
  <legend class="label">{label}</legend>
  {#each options as o (o.value)}
    <label class="radio" class:disabled={disabled || o.disabled}>
      <input class="sr" type="radio" name={group} value={o.value} bind:group={value} disabled={disabled || o.disabled} onchange={() => onchange?.(o.value)} />
      <span class="dot" aria-hidden="true"></span>
      <span class="text">{o.label}{#if o.hint}<span class="hint">{o.hint}</span>{/if}</span>
    </label>
  {/each}
</fieldset>

<style>
  .radios {
    border: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
  }
  legend {
    padding: 0;
    margin-bottom: 4px;
  }
  .radio {
    display: inline-flex;
    align-items: flex-start;
    gap: 8px;
    padding: 4px 0;
    font-size: var(--t-ui);
    cursor: pointer;
  }
  .dot {
    flex: none;
    width: 16px;
    height: 16px;
    margin-top: 2px;
    border-radius: 50%;
    border: 1.5px solid var(--line-strong);
    background: var(--bg);
    display: grid;
    place-items: center;
    transition: border-color var(--quick) var(--ease-out);
  }
  .dot::after {
    content: "";
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--accent);
    transform: scale(0);
    transition: transform var(--quick) var(--ease-out);
  }
  .radio:hover .dot {
    border-color: var(--ink-2);
  }
  input:checked + .dot {
    border-color: var(--accent);
  }
  input:checked + .dot::after {
    transform: scale(1);
  }
  input:focus-visible + .dot {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .text {
    display: flex;
    flex-direction: column;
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
