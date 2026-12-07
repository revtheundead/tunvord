<script lang="ts">
  import { onMount } from "svelte";
  import Chat from "./components/Chat.svelte";
  import Header from "./components/Header.svelte";
  import Inspect from "./components/Inspect.svelte";
  import Demo from "./components/Demo.svelte";
  import Monitors from "./components/Monitors.svelte";
  import NeedsEngine from "./components/NeedsEngine.svelte";
  import Overview from "./components/Overview.svelte";
  import PerfReadout from "./components/PerfReadout.svelte";
  import Playground from "./components/Playground.svelte";
  import Shortcuts from "./components/Shortcuts.svelte";
  import SystemStrip from "./components/SystemStrip.svelte";
  import Tour from "./components/Tour.svelte";
  import { perfRequested } from "./lib/perf";
  import { parseRecording, type Recording } from "./lib/recording";
  import { chat, focus, go, live, loadTheme, readHash, route, shortcuts, TAB_NAMES, TABS, takeToken, type Tab } from "./lib/app.svelte";

  // Keys anywhere, when the focus isn't in a text field: g then a tab's letter, / the message box,
  // f follow newest (Inspect handles its own), ? the list. Inspect handles [ ] and the arrows.
  const LETTERS: Record<string, Tab> = { o: "overview", c: "chat", p: "playground", i: "inspect", m: "monitors" };
  let pendingG = 0;
  function keys(e: KeyboardEvent): void {
    const t = e.target as HTMLElement | null;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
    if (e.altKey || e.ctrlKey || e.metaKey || shortcuts.open) return;
    if (pendingG && Date.now() - pendingG < 1500 && LETTERS[e.key]) {
      pendingG = 0;
      e.preventDefault();
      go(LETTERS[e.key]!);
      return;
    }
    pendingG = e.key === "g" ? Date.now() : 0;
    if (e.key === "?") {
      e.preventDefault();
      shortcuts.open = true;
    } else if (e.key === "/") {
      e.preventDefault();
      const box = document.querySelector<HTMLElement>("#message, #ask, #prompt");
      if (box) box.focus();
      else {
        go("chat");
        setTimeout(() => document.getElementById("message")?.focus(), 50);
      }
    } else if (e.key === "f" && route.tab !== "inspect") {
      focus.pinned = null;
    }
  }

  // The static demo (a build with --mode demo) replays the recording beside it instead of
  // connecting to an engine.
  const DEMO = import.meta.env.MODE === "demo";
  let recording = $state<Recording | null>(null);
  let demoProblem = $state<string | null>(null);

  async function playDemo(): Promise<void> {
    try {
      const r = await fetch("./session.json");
      const rec = parseRecording(await r.json());
      if (typeof rec === "string") throw new Error(rec);
      recording = rec;
      live.replay(rec);
    } catch (e) {
      demoProblem = `The recording didn't load: ${(e as Error).message}.`;
    }
  }

  onMount(() => {
    loadTheme();
    chat.load();
    const token = takeToken();
    readHash();
    addEventListener("hashchange", readHash);
    if (DEMO) void playDemo();
    else void live.start(token);
    return () => {
      removeEventListener("hashchange", readHash);
      live.stop();
    };
  });
</script>

<svelte:window onkeydown={keys} />

<a class="skip" href="#main">Skip to content</a>
<Header />
{#if perfRequested(window.location)}<PerfReadout />{/if}
<SystemStrip />
{#if DEMO}
  <Demo source={recording?.note ?? "requests a real engine served"} restart={() => recording && live.replay(recording)} />
  {#if demoProblem}<p class="problem" role="alert">{demoProblem}</p>{/if}
{/if}
{#if live.engine?.access === "token"}
  <p class="shared" role="note">
    <b>Shared on your network.</b> Anyone who can open this page sees every request's prompts and replies, from every client. The link changes when the engine restarts.
  </p>
{/if}
<main id="main" tabindex="-1">
  {#if route.tab === "overview"}
    <Overview />
  {:else if live.connection === "replay" && (route.tab === "chat" || route.tab === "playground")}
    <NeedsEngine />
  {:else if route.tab === "chat"}
    <Chat />
  {:else if route.tab === "playground"}
    <Playground />
  {:else if route.tab === "inspect"}
    <Inspect />
  {:else}
    <Monitors />
  {/if}
</main>
<Tour />
<Shortcuts />
<nav class="bottom" aria-label="Areas">
  {#each TABS as tab (tab)}
    <a href="#/{tab}" class:on={route.tab === tab} aria-current={route.tab === tab ? "page" : undefined}>{TAB_NAMES[tab]}</a>
  {/each}
</nav>

<style>
  .skip {
    position: absolute;
    left: -9999px;
  }
  .skip:focus {
    left: 8px;
    top: 8px;
    z-index: 10;
    background: var(--raised);
    padding: 6px 10px;
  }
  .shared {
    margin: 0;
    padding: 6px 20px;
    font-size: 12px;
    color: var(--ink-2);
    background: var(--surface);
    border-bottom: 1px solid var(--line);
  }
  .shared b {
    color: var(--ink);
    font-weight: 600;
  }
  main:focus {
    outline: none;
  }
  .bottom {
    display: none;
  }
  @media (max-width: 720px) {
    .bottom {
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      position: fixed;
      left: 0;
      right: 0;
      bottom: 0;
      height: 64px;
      background: var(--surface);
      border-top: 1px solid var(--line);
    }
    .bottom a {
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 44px;
      font-size: 12px;
      color: var(--ink-2);
      text-decoration: none;
      border-top: 2px solid transparent;
    }
    .bottom a.on {
      color: var(--ink);
      border-top-color: var(--accent);
    }
  }
</style>
