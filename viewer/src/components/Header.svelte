<script lang="ts">
  import OpsChip from "./OpsChip.svelte";
  import { applyTheme, focus, go, live, route, TAB_NAMES, TABS, theme, type ThemeChoice } from "../lib/app.svelte";

  const engine = $derived(live.engine);
  const next: Record<ThemeChoice, ThemeChoice> = { system: "light", light: "dark", dark: "system" };
  const recentGap = $derived(live.lastGap !== null && (live.system?.t ?? 0) - live.lastGap < 5000);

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
  <div class="id">
    <span class="mono word">tunvord</span>
    {#if engine}
      <span class="mono model">{engine.model}{engine.file_type ? ` · ${engine.file_type}` : ""}</span>
      <span class="mono path">{engine.isa.toUpperCase()} · {engine.threads} threads</span>
    {/if}
  </div>
  <nav aria-label="Areas">
    {#each TABS as tab (tab)}
      <a class="tab" class:on={route.tab === tab} href="#/{tab}" aria-current={route.tab === tab ? "page" : undefined}>{TAB_NAMES[tab]}</a>
    {/each}
  </nav>
  <div class="controls">
    <OpsChip />
    <div role="group" aria-label="Request focus" class="seg">
      <button class:on={focus.pinned === null} onclick={() => (focus.pinned = null)} aria-pressed={focus.pinned === null}>Following newest</button>
      <button
        class:on={focus.pinned !== null}
        aria-pressed={focus.pinned !== null}
        disabled={focus.pinned === null}
        title="Open any request to pin it"
        onclick={() => focus.pinned && go("inspect", focus.pinned)}>Pinned</button>
    </div>
    <span class="pill {pill.cls}" role="status" aria-label={pill.label} title={pill.label}>
      <span class="dot" aria-hidden="true"></span>{pill.text}{#if "seconds" in pill}&nbsp;<span class="mono">{pill.seconds} s</span>{/if}
    </span>
    <button class="theme" aria-label="Theme: {theme.choice}. Switch to {next[theme.choice]}" title="Theme: {theme.choice}" onclick={() => applyTheme(next[theme.choice])}>
      {#if theme.choice === "dark"}
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M13 9.5A5.5 5.5 0 1 1 6.5 3a4.5 4.5 0 0 0 6.5 6.5z"></path></svg>
      {:else if theme.choice === "light"}
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><circle cx="8" cy="8" r="3"></circle><path d="M8 1v2M8 13v2M1 8h2M13 8h2M3 3l1.4 1.4M11.6 11.6L13 13M3 13l1.4-1.4M11.6 4.4L13 3"></path></svg>
      {:else}
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="2" y="3" width="12" height="8" rx="1"></rect><path d="M6 14h4"></path></svg>
      {/if}
    </button>
  </div>
</header>

<style>
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px 24px;
    padding: 0 20px;
    border-bottom: 1px solid var(--line);
  }
  .id {
    display: flex;
    align-items: center;
    gap: 14px;
    min-height: 48px;
    flex-wrap: wrap;
  }
  .word {
    font-weight: 500;
    font-size: 15px;
    color: var(--accent);
    letter-spacing: 0.02em;
  }
  .model {
    font-size: 12px;
    color: var(--ink-2);
  }
  .path {
    font-size: 12px;
    color: var(--ink-2);
  }
  nav {
    display: flex;
    flex: 1 1 auto;
    justify-content: center;
  }
  .tab {
    padding: 0 14px;
    height: 48px;
    display: flex;
    align-items: center;
    font-size: 14px;
    color: var(--ink-2);
    text-decoration: none;
    border-bottom: 2px solid transparent;
  }
  .tab:hover {
    color: var(--ink);
  }
  .tab.on {
    color: var(--ink);
    border-bottom-color: var(--accent);
  }
  .controls {
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .seg {
    display: inline-flex;
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-control);
    padding: 2px;
  }
  .seg button {
    font: inherit;
    font-size: 12px;
    height: 26px;
    padding: 0 10px;
    border: none;
    border-radius: 4px;
    background: transparent;
    color: var(--ink-2);
    cursor: pointer;
  }
  .seg button.on {
    background: var(--phthalo);
    color: var(--ink);
  }
  .seg button:disabled {
    cursor: default;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 26px;
    padding: 0 10px;
    border-radius: 13px;
    background: var(--raised);
    font-size: 12px;
    white-space: nowrap;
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
  .theme {
    width: 32px;
    height: 32px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border: 1px solid transparent;
    border-radius: var(--radius-control);
    background: transparent;
    color: var(--ink-2);
    cursor: pointer;
  }
  .theme:hover {
    color: var(--ink);
  }
  @media (max-width: 720px) {
    header {
      flex-wrap: nowrap;
      min-height: 48px;
    }
    /* One row on a phone: the model and CPU path move into the strip's expanded part. */
    .model,
    .path {
      display: none;
    }
    nav {
      display: none;
    }
    .seg {
      display: none;
    }
  }
</style>
