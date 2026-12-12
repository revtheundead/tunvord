<script lang="ts">
  // A slider for strengths and other numbers. Never clamps: a value past the track pins the thumb
  // at that end with a ‹ or › mark, and the number field beside it holds the real value. The fill
  // grows from the origin (zero), the model default is a grey tick, and low-fluency zones are a
  // hatched warm band with their words in the legend. The thumb follows the pointer with no easing.
  // Keys: ← → one step, Shift ten, Page Up/Down ten, Home the origin, End the far end, D the
  // default.

  type Zone = { from: number; to: number; kind: "low" | "edge" };
  let {
    value = $bindable(0),
    min = 0,
    max = 1,
    step = 0.01,
    label,
    origin = 0,
    defaultValue,
    defaultLabel = "model default",
    zones = [],
    format = (v: number) => String(v),
    disabled = false,
    showEnds = true,
    oninput,
    oncommit,
  }: {
    value?: number;
    min?: number;
    max?: number;
    step?: number;
    label: string;
    origin?: number;
    defaultValue?: number;
    defaultLabel?: string;
    zones?: Zone[];
    format?: (v: number) => string;
    disabled?: boolean;
    showEnds?: boolean;
    oninput?: (v: number) => void;
    oncommit?: (v: number) => void;
  } = $props();

  let track = $state<HTMLElement | null>(null);
  let dragging = $state(false);

  const pct = (v: number) => Math.max(0, Math.min(100, ((v - min) / (max - min || 1)) * 100));
  const over = $derived(value > max ? "right" : value < min ? "left" : null);
  const at = $derived(pct(value));
  const from = $derived(pct(Math.max(min, Math.min(max, origin))));
  // A default near an end would collide with that end's number: its label sits at the end
  // instead, and the number (which the label repeats) is left out.
  const defaultEdge = $derived(
    defaultValue === undefined ? null : pct(defaultValue) <= 12 ? "start" : pct(defaultValue) >= 88 ? "end" : null,
  );
  const decimals = $derived(Math.max(0, -Math.floor(Math.log10(step) + 1e-9)));

  function snap(v: number): number {
    const s = Math.round((v - min) / step) * step + min;
    return Number(s.toFixed(decimals));
  }
  function set(v: number, commit: boolean): void {
    if (!Number.isFinite(v)) return;
    value = v;
    oninput?.(v);
    if (commit) oncommit?.(v);
  }
  function fromPointer(e: PointerEvent): number {
    const r = track!.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    return snap(min + x * (max - min));
  }
  function down(e: PointerEvent): void {
    if (disabled || !track || e.button !== 0) return;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    dragging = true;
    set(fromPointer(e), false);
    (e.currentTarget as HTMLElement).querySelector<HTMLElement>("[role=slider]")?.focus();
  }
  function moved(e: PointerEvent): void {
    if (dragging) set(fromPointer(e), false);
  }
  function up(e: PointerEvent): void {
    if (!dragging) return;
    dragging = false;
    set(fromPointer(e), true);
  }
  function keys(e: KeyboardEvent): void {
    if (disabled) return;
    const big = step * 10;
    const base = Math.max(min, Math.min(max, value));
    let v: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") v = base + (e.shiftKey ? big : step);
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") v = base - (e.shiftKey ? big : step);
    else if (e.key === "PageUp") v = base + big;
    else if (e.key === "PageDown") v = base - big;
    else if (e.key === "Home") v = origin >= min && origin <= max ? origin : min;
    else if (e.key === "End") v = max;
    else if ((e.key === "d" || e.key === "D") && defaultValue !== undefined) v = defaultValue;
    if (v === null) return;
    e.preventDefault();
    set(Number(Math.max(min, Math.min(max, v)).toFixed(decimals)), true);
  }
</script>

<div class="slider" class:disabled class:dragging>
  <!-- The pointer area: clicks and drags anywhere on the track; the keyboard works on the thumb. -->
  <div class="hit" bind:this={track} onpointerdown={down} onpointermove={moved} onpointerup={up} onpointercancel={up} role="presentation">
    <div class="zones" aria-hidden="true">
      {#each zones as z, i (i)}
        <span class="zone {z.kind}" style:left="{pct(Math.max(min, z.from))}%" style:width="{pct(Math.min(max, z.to)) - pct(Math.max(min, z.from))}%"></span>
      {/each}
    </div>
    <div class="track" aria-hidden="true">
      <span class="fill" style:left="{Math.min(from, at)}%" style:width="{Math.abs(at - from)}%"></span>
    </div>
    {#if defaultValue !== undefined && defaultValue >= min && defaultValue <= max}
      <span class="default" style:left="{pct(defaultValue)}%" aria-hidden="true"></span>
    {/if}
    <span
      class="thumb"
      class:over
      style:left="{at}%"
      role="slider"
      tabindex={disabled ? -1 : 0}
      aria-label={label}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={Math.max(min, Math.min(max, value))}
      aria-valuetext={over ? `${format(value)}, past the ${over === "right" ? "top" : "bottom"} of the slider` : format(value)}
      aria-disabled={disabled}
      onkeydown={keys}></span>
    {#if over}<span class="overflow {over}" aria-hidden="true">{over === "right" ? "›" : "‹"}</span>{/if}
  </div>
  {#if showEnds || defaultValue !== undefined}
    <div class="ends" aria-hidden="true">
      {#if showEnds}<span class="mono" class:gone={defaultEdge === "start"}>{format(min)}</span>{/if}
      {#if defaultValue !== undefined && defaultValue >= min && defaultValue <= max}
        <span class="dlabel" class:at-start={defaultEdge === "start"} class:at-end={defaultEdge === "end"} style:left={defaultEdge ? undefined : `${pct(defaultValue)}%`}>{defaultLabel} <span class="mono">{format(defaultValue)}</span></span>
      {/if}
      {#if showEnds}<span class="mono" class:gone={defaultEdge === "end"}>{format(max)}</span>{/if}
    </div>
  {/if}
</div>

<style>
  .slider {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 160px;
    flex: 1 1 220px;
  }
  .hit {
    position: relative;
    height: 28px;
    margin: 0 8px;
    cursor: pointer;
    touch-action: none;
  }
  .zones {
    position: absolute;
    inset: 6px 0;
  }
  .zone {
    position: absolute;
    top: 0;
    bottom: 0;
    background: repeating-linear-gradient(135deg, color-mix(in srgb, var(--flagged) 55%, transparent) 0 2px, transparent 2px 6px);
    border-top: 1px solid color-mix(in srgb, var(--flagged) 45%, transparent);
    border-bottom: 1px solid color-mix(in srgb, var(--flagged) 45%, transparent);
  }
  .zone.edge {
    background: repeating-linear-gradient(135deg, color-mix(in srgb, var(--flagged) 25%, transparent) 0 2px, transparent 2px 6px);
    border-color: color-mix(in srgb, var(--flagged) 22%, transparent);
  }
  .track {
    position: absolute;
    left: 0;
    right: 0;
    top: 12px;
    height: 4px;
    border-radius: 2px;
    background: var(--line);
  }
  .fill {
    position: absolute;
    top: 0;
    bottom: 0;
    border-radius: 2px;
    background: var(--accent);
  }
  .default {
    position: absolute;
    top: 6px;
    width: 2px;
    height: 16px;
    margin-left: -1px;
    background: var(--ink-2);
    border-radius: 1px;
  }
  .thumb {
    position: absolute;
    top: 6px;
    width: 16px;
    height: 16px;
    margin-left: -8px;
    border-radius: 50%;
    background: var(--ink);
    border: 3px solid var(--accent-fill);
    box-shadow: 0 0 0 1px var(--accent);
    transition: box-shadow var(--quick) var(--ease-out);
  }
  .thumb.over {
    background: var(--bg);
    border-color: var(--accent);
  }
  .hit:hover .thumb,
  .dragging .thumb {
    box-shadow: 0 0 0 4px color-mix(in srgb, var(--accent) 25%, transparent);
  }
  .thumb:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 3px;
  }
  .overflow {
    position: absolute;
    top: 3px;
    font-size: 15px;
    font-weight: 600;
    color: var(--accent);
  }
  .overflow.right {
    right: -14px;
  }
  .overflow.left {
    left: -14px;
  }
  .ends {
    position: relative;
    display: flex;
    justify-content: space-between;
    margin: 0 2px;
    min-height: 16px;
    font-size: 11.5px;
    color: var(--ink-2);
  }
  .dlabel {
    position: absolute;
    top: 0;
    transform: translateX(-50%);
    white-space: nowrap;
    color: var(--ink-2);
  }
  .dlabel.at-start {
    left: 0;
    transform: none;
  }
  .dlabel.at-end {
    right: 0;
    transform: none;
  }
  .gone {
    visibility: hidden;
  }
  .disabled {
    opacity: 0.45;
    pointer-events: none;
  }
</style>
