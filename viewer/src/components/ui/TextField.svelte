<script lang="ts">
  // A labelled text field or text area, themed. An error appears under the field it belongs to,
  // rising 4 px (quick).
  let {
    value = $bindable(""),
    label,
    hideLabel = false,
    multiline = false,
    rows = 3,
    placeholder = "",
    hint,
    error,
    id: given,
    mono = false,
    onchange,
    onkeydown,
  }: {
    value?: string;
    label: string;
    hideLabel?: boolean;
    multiline?: boolean;
    rows?: number;
    placeholder?: string;
    hint?: string;
    error?: string;
    id?: string;
    mono?: boolean;
    onchange?: (v: string) => void;
    onkeydown?: (e: KeyboardEvent) => void;
  } = $props();
  const auto = $props.id();
  const id = $derived(given ?? auto);
  const described = $derived([hint ? `${id}-hint` : "", error ? `${id}-err` : ""].filter(Boolean).join(" ") || undefined);
</script>

<div class="tf">
  <label class="label" class:sr={hideLabel} for={id}>{label}</label>
  {#if multiline}
    <textarea {id} class="input" class:mono {rows} {placeholder} bind:value aria-describedby={described} aria-invalid={!!error} onchange={() => onchange?.(value)} {onkeydown}></textarea>
  {:else}
    <input {id} class="input" class:mono {placeholder} bind:value autocomplete="off" aria-describedby={described} aria-invalid={!!error} onchange={() => onchange?.(value)} {onkeydown} />
  {/if}
  {#if hint}<span class="hint" id="{id}-hint">{hint}</span>{/if}
  {#if error}<span class="err enter" id="{id}-err">⊘ {error}</span>{/if}
</div>

<style>
  .tf {
    display: flex;
    flex-direction: column;
    gap: 5px;
    min-width: 0;
  }
  .hint {
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
  .err {
    font-size: var(--t-meta);
    color: var(--ink);
  }
  [aria-invalid="true"] {
    border-style: dashed;
  }
</style>
