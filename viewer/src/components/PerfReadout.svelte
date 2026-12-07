<script lang="ts">
  // The hidden frame-time readout, shown with ?perf=1: the 95th-percentile frame time since the
  // replay (or the page) started, and over the last 10 seconds, against the 16.7 ms bar.
  import { onDestroy, onMount } from "svelte";
  import { live } from "../lib/app.svelte";
  import { FRAME_BAR_MS, summarise, type FrameSummary } from "../lib/perf";

  let all: number[] = [];
  let recent: { at: number; ms: number }[] = [];
  let whole = $state<FrameSummary>(summarise([]));
  let last10 = $state<FrameSummary>(summarise([]));
  let frame = 0;
  let previous = 0;
  let shown = 0;

  function reset(): void {
    all = [];
    recent = [];
    previous = 0;
  }

  function tick(now: number): void {
    if (previous) {
      const ms = now - previous;
      all.push(ms);
      recent.push({ at: now, ms });
      while (recent.length && recent[0]!.at < now - 10_000) recent.shift();
    }
    previous = now;
    if (now - shown > 500) {
      shown = now;
      whole = summarise(all);
      last10 = summarise(recent.map((r) => r.ms));
    }
    frame = requestAnimationFrame(tick);
  }

  // A replay starting from its first event starts a new measurement.
  $effect(() => {
    if (live.replaying?.at === 0) reset();
  });
  // A hidden tab stops frames; the gap isn't a slow frame.
  function visibility(): void {
    previous = 0;
  }

  onMount(() => {
    document.addEventListener("visibilitychange", visibility);
    frame = requestAnimationFrame(tick);
  });
  onDestroy(() => {
    cancelAnimationFrame(frame);
    document.removeEventListener("visibilitychange", visibility);
  });

  const ms = (v: number) => (Number.isFinite(v) ? v.toFixed(1) : "–");
</script>

<aside class="perf" aria-label="Frame-time readout" role="status">
  <p><b class:miss={whole.p95 > FRAME_BAR_MS}>p95 {ms(whole.p95)} ms</b> over <span class="mono">{whole.frames}</span> frames{live.replaying ? (live.replaying.done ? " · replay ended" : ` · replay ${live.replaying.at} of ${live.replaying.of}`) : ""}</p>
  <p class="quiet">last 10 s: p95 {ms(last10.p95)} · median {ms(whole.p50)} · worst {ms(whole.worst)} · <span class="mono">{whole.over}</span> over {FRAME_BAR_MS} ms</p>
</aside>

<style>
  .perf {
    position: fixed;
    right: 8px;
    bottom: 8px;
    z-index: 50;
    max-width: calc(100vw - 16px);
    padding: 8px 10px;
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-control);
    background: var(--raised);
    color: var(--ink);
    font: 13px/1.4 var(--font-mono);
    pointer-events: none;
  }
  p {
    margin: 0;
  }
  .quiet {
    color: var(--ink-2);
    font-size: 12px;
  }
  .miss {
    color: var(--blocked);
  }
</style>
