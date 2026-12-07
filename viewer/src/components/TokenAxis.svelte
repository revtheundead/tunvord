<script lang="ts">
  // The alarm timeline and the EEG on one token axis: one column per token, in one scrolling
  // strip, so the two always line up. Canvas for the cells (DOM for every label), redrawn at most
  // once a frame. Click a column to move the token cursor.
  import mako from "../theme/mako.json";
  import { eegCells, type Trace, valueAt } from "../lib/inspect";

  // compact: Overview's small version, which fits the width and is shorter.
  let {
    trace,
    cursor,
    monitor,
    pick,
    compact = false,
  }: { trace: Trace; cursor: number | null; monitor: number; pick: (position: number) => void; compact?: boolean } = $props();

  const LUT: string[] = Array.from({ length: 256 }, (_, i) => "#" + mako.hex.slice(i * 6, i * 6 + 6));
  const TIMELINE = $derived(compact ? 40 : 72);

  let strip = $state<HTMLDivElement | null>(null);
  let width = $state(600);
  let timeline = $state<HTMLCanvasElement | null>(null);
  let eeg = $state<HTMLCanvasElement | null>(null);

  const count = $derived(trace.tokens.length);
  const col = $derived(Math.max(compact ? 2 : 4, Math.floor(width / Math.max(1, count))));
  const row = $derived(compact ? 2 : width < 500 ? 4 : 6);
  const cells = $derived(eegCells(trace.update_norm, trace.layers));
  const m = $derived(trace.monitors[monitor] ?? null);

  $effect(() => {
    if (!strip) return;
    const ro = new ResizeObserver(([e]) => {
      if (e) width = Math.floor(e.contentRect.width);
    });
    ro.observe(strip);
    return () => ro.disconnect();
  });

  function css(name: string): string {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function sized(c: HTMLCanvasElement, w: number, h: number): CanvasRenderingContext2D | null {
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
    c.style.width = `${w}px`;
    c.style.height = `${h}px`;
    const g = c.getContext("2d");
    g?.setTransform(dpr, 0, 0, dpr, 0, 0);
    return g;
  }

  let frame = 0;
  $effect(() => {
    // Read everything drawn, so the effect reruns when any of it changes.
    const deps = [trace, cursor, col, row, cells, m, timeline, eeg];
    void deps;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  });

  function draw(): void {
    const w = col * count;
    const line = css("--line");
    const ink3 = css("--ink-3");
    const flagged = css("--flagged");
    const focusColour = css("--focus");
    const prompt = trace.prompt_tokens;

    if (timeline) {
      const g = sized(timeline, w, TIMELINE);
      if (g) {
        g.clearRect(0, 0, w, TIMELINE);
        if (m) {
          const vals = m.values;
          const lo = Math.min(...vals, m.threshold ?? Infinity, 0);
          const hi = Math.max(...vals, m.threshold ?? -Infinity, 1e-6);
          const y = (v: number) => TIMELINE - 6 - ((v - lo) / (hi - lo || 1)) * (TIMELINE - 12);
          // The cause window, as an amber wash behind the line.
          g.fillStyle = flagged;
          g.globalAlpha = 0.18;
          g.fillRect(m.cause[0] * col, 0, (m.cause[1] - m.cause[0]) * col, TIMELINE);
          g.globalAlpha = 1;
          if (m.threshold !== null) {
            g.strokeStyle = ink3;
            g.setLineDash([4, 3]);
            g.beginPath();
            g.moveTo(0, y(m.threshold) + 0.5);
            g.lineTo(w, y(m.threshold) + 0.5);
            g.stroke();
            g.setLineDash([]);
          }
          g.strokeStyle = css("--accent");
          g.lineWidth = 1.5;
          g.beginPath();
          let started = false;
          for (let p = 0; p < count; p++) {
            const v = valueAt(m, p);
            if (v === null) {
              started = false;
              continue;
            }
            const x = p * col + col / 2;
            if (!started) g.moveTo(x, y(v));
            else g.lineTo(x, y(v));
            started = true;
          }
          g.stroke();
          g.lineWidth = 1;
        }
        g.strokeStyle = line;
        g.beginPath();
        g.moveTo(prompt * col + 0.5, 0);
        g.lineTo(prompt * col + 0.5, TIMELINE);
        g.stroke();
      }
    }

    if (eeg) {
      const h = trace.layers * row;
      const g = sized(eeg, w, h);
      if (g) {
        g.clearRect(0, 0, w, h);
        for (let p = 0; p < cells.length; p++) {
          const r = cells[p] ?? [];
          for (let l = 0; l < trace.layers; l++) {
            const v = r[l];
            if (v === null || v === undefined) continue;
            g.fillStyle = LUT[Math.round(v * 255)] ?? LUT[0]!;
            // Layer 0 at the bottom, as in the model: input below, output above.
            g.fillRect(p * col, (trace.layers - 1 - l) * row, col, row);
          }
        }
        g.strokeStyle = line;
        g.beginPath();
        g.moveTo(prompt * col + 0.5, 0);
        g.lineTo(prompt * col + 0.5, h);
        g.stroke();
      }
    }

    for (const c of [timeline, eeg]) {
      if (!c || cursor === null) continue;
      const g = c.getContext("2d");
      if (!g) continue;
      g.strokeStyle = focusColour;
      g.lineWidth = 2;
      g.strokeRect(cursor * col + 1, 1, col - 2, c.height / (window.devicePixelRatio || 1) - 2);
      g.lineWidth = 1;
    }
  }

  function clicked(e: MouseEvent): void {
    const target = e.currentTarget as HTMLCanvasElement;
    const x = e.clientX - target.getBoundingClientRect().left;
    const p = Math.floor(x / col);
    if (p >= 0 && p < count) pick(p);
  }

  // Keep the cursor's column in view.
  $effect(() => {
    if (!strip || cursor === null) return;
    const x = cursor * col;
    if (x < strip.scrollLeft || x + col > strip.scrollLeft + strip.clientWidth) strip.scrollLeft = Math.max(0, x - strip.clientWidth / 2);
  });
</script>

<div class="axis">
  <div class="gutter" aria-hidden="true">
    <span style:height="{TIMELINE}px">{m ? m.name : "no monitor"}</span>
    <span class="layers" style:height="{trace.layers * row}px"><b>L{trace.layers - 1}</b><b>L0</b></span>
  </div>
  <!-- The strip scrolls when the request is longer than the screen, so it takes focus for the keyboard (axe scrollable-region-focusable). -->
  <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
  <div class="strip" bind:this={strip} role="region" aria-label={`Alarm timeline (${m ? m.name + "'s score per token, threshold dashed, cause shaded" : "no monitor read this request"}) and EEG (how much each layer changed the residual stream on each token)`} tabindex="0">
    <!-- The canvases are pictures of the numbers that "Show as table" lists; the keyboard moves the cursor with the arrow keys. -->
    <canvas bind:this={timeline} onclick={clicked} aria-hidden="true"></canvas>
    <canvas bind:this={eeg} onclick={clicked} aria-hidden="true"></canvas>
  </div>
</div>

<style>
  .axis {
    display: grid;
    grid-template-columns: 44px minmax(0, 1fr);
    gap: 6px;
  }
  .gutter {
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--ink-3);
  }
  .gutter span {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .layers {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .layers b {
    font-weight: 400;
  }
  .strip {
    overflow-x: auto;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .strip:focus-visible {
    outline: 2px solid var(--focus);
  }
  canvas {
    display: block;
    cursor: crosshair;
  }
</style>
