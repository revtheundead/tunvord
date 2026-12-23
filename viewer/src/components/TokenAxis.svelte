<script lang="ts">
  // The alarm timeline and the EEG on one token axis: one column per token, in one scrolling
  // strip, so the two always line up. Canvas for the cells (DOM for every label), redrawn at most
  // once a frame. Click a column to move the token cursor.
  import mako from "../theme/mako.json";
  import { columnAt, columnEdges, eegCells, FOLD_WIDTH, type Span, type Trace, valueAt } from "../lib/trace";
  import { easeOut, leave, QUICK, reduced, SLOW, STANDARD, swap } from "../lib/motion";

  // compact: Overview's small version, which fits the width and is shorter.
  // fold: the thinking tokens, when they are folded into one labelled column; unfold opens them.
  let {
    trace,
    cursor,
    monitor,
    pick,
    compact = false,
    layer = null,
    glow = false,
    fold = null,
    unfold,
  }: { trace: Trace; cursor: number | null; monitor: number; pick: (position: number) => void; compact?: boolean; layer?: number | null; glow?: boolean; fold?: Span | null; unfold?: () => void } = $props();

  const LUT: string[] = Array.from({ length: 256 }, (_, i) => "#" + mako.hex.slice(i * 6, i * 6 + 6));
  const TIMELINE = $derived(compact ? 40 : 72);

  let strip = $state<HTMLDivElement | null>(null);
  let width = $state(600);
  let timeline = $state<HTMLCanvasElement | null>(null);
  let eeg = $state<HTMLCanvasElement | null>(null);

  const count = $derived(trace.tokens.length);
  // Where each column starts and ends once everything has settled; `drawn` is where they are now.
  const edges = $derived(columnEdges(count, width, compact ? 2 : 4, fold));
  const row = $derived(compact ? 2 : width < 500 ? 4 : 6);
  const cells = $derived(eegCells(trace.update_norm, trace.layers));
  const m = $derived(trace.monitors[monitor] ?? null);

  $effect(() => {
    if (!strip) return;
    let refit = 0;
    const ro = new ResizeObserver(([e]) => {
      if (!e) return;
      const w = Math.floor(e.contentRect.width);
      // A large change (a resize or a phone turning) redraws every column: a quick crossfade
      // instead of a jump. Small changes just redraw.
      if (Math.abs(w - width) > 40 && width !== 600 && !reduced() && performance.now() - refit > 300) {
        refit = performance.now();
        strip?.animate([{ opacity: 0.35 }, { opacity: 1 }], { duration: QUICK, easing: "cubic-bezier(0.2, 0, 0, 1)" });
      }
      width = w;
    });
    ro.observe(strip);
    return () => ro.disconnect();
  });

  function css(name: string): string {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function sized(c: HTMLCanvasElement, w: number, h: number): CanvasRenderingContext2D | null {
    const dpr = window.devicePixelRatio || 1;
    // Setting a canvas's size, even to the same value, throws its pixels away and allocates new
    // ones. Both callers clear it before drawing.
    const [pw, ph] = [Math.round(w * dpr), Math.round(h * dpr)];
    if (c.width !== pw) c.width = pw;
    if (c.height !== ph) c.height = ph;
    c.style.width = `${w}px`;
    c.style.height = `${h}px`;
    const g = c.getContext("2d");
    g?.setTransform(dpr, 0, 0, dpr, 0, 0);
    return g;
  }

  // New columns arrive with a short draw-in: a wipe from the left edge of the new columns, quick,
  // ease-out. Arrival only: a cell is drawn at its final colour or not at all, never blended.
  let shownFor = "";
  let shownCount = 0;
  let arrival = { from: 0, start: 0 };
  let frame = 0;
  // Folding or unfolding: every column glides from its old place to its new one. Only places
  // move; a cell keeps its own colour throughout.
  let drawn: number[] = [];
  let move: { from: number[]; start: number } | null = null;
  let foldKey: string | null = null;
  $effect(() => {
    const key = `${trace.id} ${fold ? "folded" : ""}`;
    if (foldKey !== null && key !== foldKey && key.split(" ")[0] === foldKey.split(" ")[0] && !reduced() && drawn.length === edges.length) {
      move = { from: drawn, start: performance.now() };
    }
    foldKey = key;
  });
  function places(now: number): number[] {
    if (!move || move.from.length !== edges.length) {
      move = null;
      return edges;
    }
    const t = (now - move.start) / STANDARD;
    if (t >= 1) {
      move = null;
      return edges;
    }
    const k = easeOut(Math.max(0, t));
    const from = move.from;
    return edges.map((x, i) => from[i]! + (x - from[i]!) * k);
  }
  $effect(() => {
    // Read everything drawn, so the effect reruns when any of it changes.
    const deps = [trace, cursor, edges, row, cells, m, timeline, eeg, layer];
    void deps;
    if (trace.id !== shownFor) {
      shownFor = trace.id;
      shownCount = count;
      arrival = { from: count, start: 0 };
    } else if (count > shownCount) {
      arrival = { from: shownCount, start: reduced() || compact ? 0 : performance.now() };
      shownCount = count;
    }
    cancelAnimationFrame(frame);
    clearTimeout(ambient);
    // The compact view is ambient (tier 3): at most four draws a second.
    const wait = compact && !glowing(performance.now()) ? lastDraw + 250 - performance.now() : 0;
    if (wait > 0) ambient = setTimeout(() => (frame = requestAnimationFrame(draw)), wait);
    else frame = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(frame);
      clearTimeout(ambient);
    };
  });
  let ambient: ReturnType<typeof setTimeout> | undefined;
  let lastDraw = 0;

  // Tier 1: an alarm that just arrived plays one slow glow on its cause window, after the banner
  // has slid in (standard), as it does on the banner and the badge. Reduced motion: none.
  let glowStart = 0;
  let glowFor = "";
  $effect(() => {
    if (glow && trace.id !== glowFor && !reduced()) {
      glowFor = trace.id;
      glowStart = performance.now() + STANDARD;
      // The alarm can land on a request already drawn, when nothing else asks for a frame.
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(draw);
    }
  });
  function glowAlpha(now: number): number {
    if (!glowStart) return 0;
    const t = (now - glowStart) / SLOW;
    if (t < 0 || t >= 1) return 0;
    return t < 0.35 ? t / 0.35 : (1 - t) / 0.65;
  }
  const glowing = (now: number) => glowStart > 0 && now < glowStart + SLOW;

  // How far the newest columns have been revealed, 0 to 1.
  function revealed(now: number): number {
    if (!arrival.start) return 1;
    return easeOut(Math.min(1, (now - arrival.start) / QUICK));
  }

  // The EEG at one pixel a cell. While columns glide only their places change, so each frame
  // stretches this picture's columns instead of filling thousands of cells again.
  let picture: { of: typeof cells; canvas: HTMLCanvasElement } | null = null;
  function cellPicture(): HTMLCanvasElement {
    if (picture?.of === cells) return picture.canvas;
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, cells.length);
    canvas.height = trace.layers;
    const g = canvas.getContext("2d");
    cells.forEach((column, p) =>
      column.forEach((v, l) => {
        if (!g || v === null || v === undefined) return;
        g.fillStyle = LUT[Math.round(v * 255)] ?? LUT[0]!;
        g.fillRect(p, trace.layers - 1 - l, 1, 1);
      }),
    );
    picture = { of: cells, canvas };
    return canvas;
  }

  function draw(now: number = performance.now()): void {
    lastDraw = now;
    const shown = revealed(now);
    const x = places(now);
    drawn = x;
    const w = x[count] ?? 0;
    // While columns glide the canvases keep the wider of the two widths, so no frame resizes them.
    const across = move ? Math.max(move.from[count] ?? 0, edges[count] ?? 0) : w;
    const arrived = x[Math.min(arrival.from, count)] ?? 0;
    const limit = arrived + (w - arrived) * shown;
    // A span of columns, never thinner than a line: a cause inside the fold still shows.
    const span = (a: number, b: number): [number, number] => [x[a] ?? 0, Math.max(2, (x[b] ?? w) - (x[a] ?? 0))];
    const folded = (p: number) => !!fold && p >= fold[0] && p < fold[1];
    const line = css("--line");
    const ink3 = css("--ink-3");
    const flagged = css("--flagged");
    const focusColour = css("--focus");
    const prompt = trace.prompt_tokens;

    if (timeline) {
      const g = sized(timeline, across, TIMELINE);
      if (g) {
        g.clearRect(0, 0, across, TIMELINE);
        if (m) {
          const vals = m.values;
          const lo = Math.min(...vals, m.threshold ?? Infinity, 0);
          const hi = Math.max(...vals, m.threshold ?? -Infinity, 1e-6);
          const y = (v: number) => TIMELINE - 6 - ((v - lo) / (hi - lo || 1)) * (TIMELINE - 12);
          // The cause window, as an amber wash behind the line.
          g.fillStyle = flagged;
          g.globalAlpha = 0.18;
          const [cx, cw] = span(m.cause[0], m.cause[1]);
          g.fillRect(cx, 0, cw, TIMELINE);
          const a = glowAlpha(now);
          if (a > 0) {
            g.globalAlpha = a;
            g.strokeStyle = flagged;
            g.lineWidth = 2;
            g.shadowColor = flagged;
            g.shadowBlur = 12;
            g.strokeRect(cx + 1, 1, Math.max(1, cw - 2), TIMELINE - 2);
            g.shadowBlur = 0;
            g.lineWidth = 1;
          }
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
          g.save();
          g.beginPath();
          g.rect(0, 0, limit, TIMELINE);
          g.clip();
          g.strokeStyle = css("--accent");
          g.lineWidth = 1.5;
          g.beginPath();
          let started = false;
          for (let p = 0; p < count; p++) {
            const v = valueAt(m, p);
            // No line across a closed fold: its values are behind the label.
            if (v === null || (folded(p) && !move)) {
              started = false;
              continue;
            }
            const at = (x[p]! + x[p + 1]!) / 2;
            if (!started) g.moveTo(at, y(v));
            else g.lineTo(at, y(v));
            started = true;
          }
          g.stroke();
          g.restore();
          g.lineWidth = 1;
        }
        g.strokeStyle = line;
        g.beginPath();
        g.moveTo((x[prompt] ?? w) + 0.5, 0);
        g.lineTo((x[prompt] ?? w) + 0.5, TIMELINE);
        g.stroke();
      }
    }

    if (eeg) {
      const h = trace.layers * row;
      const g = sized(eeg, across, h);
      if (g) {
        g.clearRect(0, 0, across, h);
        g.imageSmoothingEnabled = false;
        for (let p = 0; p < cells.length; p++) {
          const left = x[p]!;
          if (left >= limit) break;
          if (move) {
            g.drawImage(cellPicture(), p, 0, 1, trace.layers, left, 0, Math.min(x[p + 1]! - left, limit - left), h);
            continue;
          }
          if (folded(p)) continue;
          const r = cells[p] ?? [];
          for (let l = 0; l < trace.layers; l++) {
            const v = r[l];
            if (v === null || v === undefined) continue;
            g.fillStyle = LUT[Math.round(v * 255)] ?? LUT[0]!;
            // Layer 0 at the bottom, as in the model: input below, output above.
            g.fillRect(left, (trace.layers - 1 - l) * row, Math.min(x[p + 1]! - left, limit - left), row);
          }
        }
        g.strokeStyle = line;
        g.beginPath();
        g.moveTo((x[prompt] ?? w) + 0.5, 0);
        g.lineTo((x[prompt] ?? w) + 0.5, h);
        g.stroke();
        // A linked layer (a monitor's read site) is outlined across the whole request.
        if (layer !== null && layer >= 0 && layer < trace.layers) {
          g.strokeStyle = focusColour;
          g.lineWidth = 1.5;
          g.strokeRect(0.75, (trace.layers - 1 - layer) * row + 0.75, w - 1.5, row - 1.5);
          g.lineWidth = 1;
        }
      }
    }

    for (const c of [timeline, eeg]) {
      if (!c || cursor === null) continue;
      const g = c.getContext("2d");
      if (!g) continue;
      g.strokeStyle = focusColour;
      g.lineWidth = 2;
      const [cx, cw] = folded(cursor) && fold ? span(fold[0], fold[1]) : span(cursor, cursor + 1);
      g.strokeRect(cx + 1, 1, Math.max(1, cw - 2), c.height / (window.devicePixelRatio || 1) - 2);
      g.lineWidth = 1;
    }
    if (shown < 1 || move || glowing(now)) frame = requestAnimationFrame(draw);
  }

  function clicked(e: MouseEvent): void {
    const target = e.currentTarget as HTMLCanvasElement;
    const x = e.clientX - target.getBoundingClientRect().left;
    const p = columnAt(edges, x);
    if (p !== null) pick(p);
  }

  // Keep the cursor's column in view.
  $effect(() => {
    if (!strip || cursor === null) return;
    const x = edges[cursor] ?? 0;
    if (x < strip.scrollLeft || (edges[cursor + 1] ?? x) > strip.scrollLeft + strip.clientWidth) strip.scrollLeft = Math.max(0, x - strip.clientWidth / 2);
  });
</script>

<div class="axis">
  <div class="gutter" aria-hidden="true">
    <span style:height="{TIMELINE}px">{m ? m.name : "no monitor"}</span>
    <span class="layers" style:height="{trace.layers * row}px"><b>L{trace.layers - 1}</b>{#if layer !== null && !compact}<b class="read" style:top="{(trace.layers - 1 - layer) * row + row / 2 - 7}px">L{layer} ▸</b>{/if}<b>L0</b></span>
  </div>
  <!-- The strip scrolls when the request is longer than the screen, so it takes focus for the keyboard (axe scrollable-region-focusable). -->
  <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
  <div class="strip" bind:this={strip} role="region" aria-label={`Alarm timeline (${m ? m.name + "'s score per token, threshold dashed, cause shaded" : "no monitor read this request"}) and EEG (how much each layer changed the residual stream on each token)`} tabindex="0">
    <!-- The canvases are pictures of the numbers that "Show as table" lists; the keyboard moves the cursor with the arrow keys. -->
    <canvas bind:this={timeline} onclick={clicked} aria-hidden="true"></canvas>
    <canvas bind:this={eeg} onclick={clicked} aria-hidden="true"></canvas>
    {#if fold}
      <button
        type="button"
        class="fold"
        class:holds={cursor !== null && cursor >= fold[0] && cursor < fold[1]}
        style:left="{edges[fold[0]]}px"
        style:width="{FOLD_WIDTH}px"
        in:swap={{ delay: reduced() ? 0 : STANDARD - QUICK }}
        out:leave
        aria-label="Thinking, {fold[1] - fold[0]} tokens, folded. Show them on the axis."
        onclick={unfold}><span>thinking · {fold[1] - fold[0]}</span></button>
    {/if}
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
  .layers {
    position: relative;
  }
  .layers b {
    font-weight: 400;
  }
  .layers .read {
    position: absolute;
    right: 0;
    color: var(--focus);
    font-weight: 500;
  }
  .strip {
    position: relative;
    overflow-x: auto;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .strip:focus-visible {
    outline: 2px solid var(--focus);
  }
  /* The folded thinking tokens: one labelled column over both canvases. */
  .fold {
    position: absolute;
    top: 0;
    bottom: 0;
    padding: 0;
    display: grid;
    place-items: center;
    border: 1px dashed var(--teal);
    border-radius: 2px;
    background: var(--surface);
    color: var(--teal);
    font-family: var(--font-mono);
    font-size: 11px;
    cursor: pointer;
  }
  .fold span {
    writing-mode: vertical-rl;
    transform: rotate(180deg);
    white-space: nowrap;
  }
  .fold:hover {
    background: var(--raised);
  }
  .fold.holds,
  .fold:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: -2px;
  }
  canvas {
    display: block;
    cursor: crosshair;
  }
</style>
