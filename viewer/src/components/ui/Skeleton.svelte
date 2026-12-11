<script lang="ts">
  // A static placeholder while something loads: grey bars where text will be. No shimmer: nothing
  // moves while idle unless it reflects live data.
  let { lines = 3, label = "Loading" }: { lines?: number; label?: string } = $props();
</script>

<div class="skeleton" role="status" aria-label={label}>
  {#each Array.from({ length: lines }, (_, i) => i) as i (i)}
    <span class="bar" style:width="{i === lines - 1 ? 58 : 92 - ((i * 13) % 20)}%"></span>
  {/each}
  <span class="sr">{label}…</span>
</div>

<style>
  .skeleton {
    display: flex;
    flex-direction: column;
    gap: 9px;
    padding: 4px 0;
  }
  .bar {
    height: 10px;
    border-radius: 5px;
    background: var(--raised);
  }
</style>
