<script lang="ts">
  // Opens a file picker from a button that looks like the others. The native input stays in the
  // page, visually hidden, so the keyboard and screen readers reach it.
  let { label, accept, size = "md", onfile }: { label: string; accept?: string; size?: "sm" | "md"; onfile: (file: File) => void } = $props();
  const id = $props.id();
</script>

<span class="file">
  <input {id} class="sr" type="file" {accept} onchange={(e) => { const f = e.currentTarget.files?.[0]; if (f) onfile(f); e.currentTarget.value = ""; }} />
  <label for={id} class="btn" class:small={size === "sm"}>{label}</label>
</span>

<style>
  .file {
    display: inline-flex;
  }
  input:focus-visible + label {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
</style>
