<script lang="ts">
  import { tick } from "svelte";
  import OpsChip from "./OpsChip.svelte";
  import Segmented from "./ui/Segmented.svelte";
  import Tooltip from "./ui/Tooltip.svelte";
  import { applyTheme, focus, go, live, route, TAB_NAMES, TABS, theme, type ThemeChoice } from "../lib/app.svelte";

  const engine = $derived(live.engine);
  const next: Record<ThemeChoice, ThemeChoice> = { system: "light", light: "dark", dark: "system" };
  const recentGap = $derived(live.lastGap !== null && (live.system?.t ?? 0) - live.lastGap < 5000);

  // The active tab's rule slides from the old tab to the new one (standard, ease-out).
  let nav = $state<HTMLElement | null>(null);
  let rule = $state({ x: 0, w: 0, ready: false });
  function measure(): void {
    const el = nav?.querySelector<HTMLElement>("a.on");
    if (el) rule = { x: el.offsetLeft, w: el.offsetWidth, ready: rule.ready || el.offsetWidth > 0 };
  }
  $effect(() => {
    void route.tab;
    void tick().then(measure);
  });
  $effect(() => {
    if (!nav) return;
    const ro = new ResizeObserver(measure);
    ro.observe(nav);
    return () => ro.disconnect();
  });

  const following = $derived<"follow" | "pinned">(focus.pinned === null ? "follow" : "pinned");
  function setFocus(v: "follow" | "pinned"): void {
    if (v === "follow") focus.pinned = null;
    else if (focus.pinned) go("requests", focus.pinned);
  }

  const pill = $derived.by(() => {
    switch (live.connection) {
      case "live":
        return recentGap ? { cls: "gap", text: "gap", label: "Some live updates were dropped; the view caught up" } : { cls: "live", text: "live", label: "Connected" };
      case "connecting":
        return { cls: "reconnecting", text: "connecting", label: "Connecting to the engine" };
      case "reconnecting":
        return { cls: "reconnecting", text: "reconnecting", label: "Reconnecting to the engine" };
      case "replay":
        return { cls: "replay", text: "recording", label: "A recorded session, replayed in this browser: no engine is connected" };
      case "offline":
        return { cls: "offline", text: "offline · retry in", seconds: live.retryIn, label: "The engine isn't answering" };
      default:
        return { cls: "offline", text: "not connected", label: live.problem };
    }
  });
</script>

<header>
  <div class="frame bar">
    <div class="id">
      <a class="word mono" href="#/overview" aria-label="tunvord, Overview">tunvord</a>
      {#if engine}
        <span class="engine">
          <span class="mono">{engine.model}{engine.file_type ? ` · ${engine.file_type}` : ""}</span>
          <span class="mono path">{engine.isa.toUpperCase()} · {engine.threads} threads</span>
        </span>
      {/if}
    </div>
    <nav aria-label="Areas" bind:this={nav}>
      {#each TABS as tab (tab)}
        <a class="tab" class:on={route.tab === tab} href="#/{tab}" aria-current={route.tab === tab ? "page" : undefined}>{TAB_NAMES[tab]}</a>
      {/each}
      <span class="rule" class:ready={rule.ready} style:transform="translateX({rule.x}px) scaleX({rule.w / 100})" aria-hidden="true"></span>
    </nav>
    <div class="controls">
      <OpsChip />
      <span class="focus">
        <Segmented
          label="Request focus"
          size="sm"
          value={following}
          options={[
            { value: "follow", label: "Following newest" },
            { value: "pinned", label: "Pinned", disabled: focus.pinned === null },
          ]}
          onchange={setFocus} />
      </span>
      <span class="pill {pill.cls}" role="status" aria-label={pill.label} title={pill.label}>
        <span class="dot" aria-hidden="true"></span>{#key pill.text}<span class="word-swap">{pill.text}</span>{/key}{#if "seconds" in pill}&nbsp;<span class="mono">{pill.seconds} s</span>{/if}
      </span>
      <Tooltip text="Theme: {theme.choice}. Click for {next[theme.choice]}." placement="bottom">
        <button class="btn quiet icon theme" aria-label="Theme: {theme.choice}. Switch to {next[theme.choice]}" onclick={() => applyTheme(next[theme.choice])}>
          {#if theme.choice === "dark"}
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M13 9.5A5.5 5.5 0 1 1 6.5 3a4.5 4.5 0 0 0 6.5 6.5z"></path></svg>
          {:else if theme.choice === "light"}
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><circle cx="8" cy="8" r="3"></circle><path d="M8 1v2M8 13v2M1 8h2M13 8h2M3 3l1.4 1.4M11.6 11.6L13 13M3 13l1.4-1.4M11.6 4.4L13 3"></path></svg>
          {:else}
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="2" y="3" width="12" height="8" rx="1"></rect><path d="M6 14h4"></path></svg>
          {/if}
        </button>
      </Tooltip>
    </div>
  </div>
</header>

<style>
  header {
    position: sticky;
    top: 0;
    z-index: 20;
    background: color-mix(in srgb, var(--bg) 92%, transparent);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--line);
  }
  .bar {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
    align-items: center;
    gap: 8px 24px;
    min-height: 52px;
  }
  .id {
    display: flex;
    align-items: baseline;
    gap: 14px;
    min-width: 0;
  }
  .word {
    font-weight: 500;
    font-size: 16px;
    color: var(--accent);
    letter-spacing: 0.02em;
    text-decoration: none;
  }
  .engine {
    display: flex;
    gap: 12px;
    font-size: var(--t-meta);
    color: var(--ink-2);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  nav {
    position: relative;
    display: flex;
    justify-content: center;
  }
  .tab {
    padding: 0 14px;
    height: 52px;
    display: flex;
    align-items: center;
    font-size: var(--t-body);
    color: var(--ink-2);
    text-decoration: none;
    transition: color var(--quick) var(--ease-out);
  }
  .tab:hover {
    color: var(--ink);
  }
  .tab.on {
    color: var(--ink);
    font-weight: 500;
  }
  .tab:focus-visible {
    outline-offset: -4px;
  }
  .rule {
    position: absolute;
    left: 0;
    bottom: -1px;
    width: 100px;
    height: 2px;
    transform-origin: 0 0;
    background: var(--accent);
    opacity: 0;
  }
  .rule.ready {
    opacity: 1;
    transition: transform var(--standard) var(--ease-out);
  }
  .controls {
    justify-self: end;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 26px;
    padding: 0 10px;
    border-radius: 13px;
    background: var(--surface);
    border: 1px solid var(--line);
    font-size: var(--t-meta);
    white-space: nowrap;
  }
  .word-swap {
    animation: tv-fade var(--quick) var(--ease-out);
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
  }
  .live {
    color: var(--accent);
  }
  .live .dot {
    background: var(--accent);
  }
  .reconnecting {
    color: var(--teal);
  }
  .reconnecting .dot {
    border: 1.5px dashed var(--teal);
  }
  .gap {
    color: var(--ink-2);
  }
  .gap .dot {
    border-radius: 2px;
    background: repeating-linear-gradient(135deg, transparent 0 2px, var(--line-strong) 2px 4px);
    border: 1px solid var(--line-strong);
  }
  .replay {
    color: var(--accent);
  }
  /* A ring, not a filled dot: what you see was recorded, not live. */
  .replay .dot {
    border: 1.5px solid var(--accent);
  }
  .offline {
    color: var(--ink-2);
  }
  .offline .dot {
    border-radius: 1px;
    border: 1.5px solid var(--ink-2);
  }
  @media (max-width: 1280px) {
    .path {
      display: none;
    }
  }
  @media (max-width: 1100px) {
    .bar {
      grid-template-columns: auto minmax(0, 1fr) auto;
    }
    .engine,
    .focus {
      display: none;
    }
    .tab {
      padding: 0 10px;
    }
  }
  @media (max-width: 720px) {
    .bar {
      grid-template-columns: minmax(0, 1fr) auto;
      min-height: 48px;
    }
    /* One row on a phone: the model and CPU path move into the strip's expanded part. */
    nav {
      display: none;
    }
  }
</style>
