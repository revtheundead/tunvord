<script lang="ts">
  // Progress of a real job (a model load, a concept build): the bar snaps to each value the engine
  // reports, never eases between them, and the words say how far: "4 of 10".
  let { value, max, label, unit = "" }: { value: number; max: number; label: string; unit?: string } = $props();
  const pct = $derived(max > 0 ? Math.max(0, Math.min(100, (value / max) * 100)) : 0);
</script>

<div class="progress">
  <div class="row">
    <span class="what">{label}</span>
    <span class="mono count">{value} of {max}{unit ? ` ${unit}` : ""}</span>
  </div>
  <div class="track" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={max} aria-valuenow={value}>
    <span class="fill" style:width="{pct}%"></span>
  </div>
</div>

<style>
  .progress {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .row {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
  .track {
    height: 6px;
    border-radius: 3px;
    background: var(--line);
    overflow: hidden;
  }
  .fill {
    display: block;
    height: 100%;
    background: var(--accent);
  }
</style>
