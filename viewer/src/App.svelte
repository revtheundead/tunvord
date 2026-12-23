<script lang="ts">
  import { onMount } from "svelte";
  import AlarmBanner from "./components/AlarmBanner.svelte";
  import Chat from "./components/Chat.svelte";
  import Header from "./components/Header.svelte";
  import Requests from "./components/Requests.svelte";
  import Demo from "./components/Demo.svelte";
  import Monitors from "./components/Monitors.svelte";
  import NeedsEngine from "./components/NeedsEngine.svelte";
  import Overview from "./components/Overview.svelte";
  import PerfReadout from "./components/PerfReadout.svelte";
  import Playground from "./components/Playground.svelte";
  import RecordedPlayground from "./components/RecordedPlayground.svelte";
  import { parseChatRecording, parsePlaygroundRecording, type PlaygroundRecording } from "./lib/recorded";
  import Shortcuts from "./components/Shortcuts.svelte";
  import SystemStrip from "./components/SystemStrip.svelte";
  import Tour from "./components/Tour.svelte";
  import { perfRequested } from "./lib/perf";
  import { glideOnTurn, swap } from "./lib/motion";
  import { parseRecording, type Recording } from "./lib/recording";
  import { chat, focus, go, live, loadTheme, readHash, route, shortcuts, TAB_NAMES, TABS, takeToken, type Tab } from "./lib/app.svelte";

  // Keys anywhere, when the focus isn't in a text field: g then a tab's letter, / the message box,
  // f follow newest (Requests handles its own), ? the list. Requests handles [ ] and the arrows.
  const LETTERS: Record<string, Tab> = { o: "overview", c: "chat", p: "playground", r: "requests", m: "monitors" };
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
    } else if (e.key === "f" && route.tab !== "requests") {
      focus.pinned = null;
    }
  }

  // The static demo (a build with --mode demo) replays the recording beside it instead of
  // connecting to an engine. The component gallery (#/gallery) is for review only: it is in the dev
  // server and the gallery build, never in the engine's or the demo's bundle.
  const GALLERY = import.meta.env.DEV || import.meta.env.MODE === "gallery";
  const DEMO = import.meta.env.MODE === "demo" || import.meta.env.MODE === "gallery";
  let gallery = $state(false);
  let main = $state<HTMLElement | null>(null);
  $effect(() => (main ? glideOnTurn(main, ".card, .tile, .msg") : undefined));
  const Gallery = GALLERY ? import("./gallery/Gallery.svelte") : null;
  function checkGallery(): void {
    gallery = GALLERY && location.hash.startsWith("#/gallery");
  }
  let recording = $state<Recording | null>(null);
  let demoProblem = $state<string | null>(null);

  // The demo's recorded Chat and Playground, if the build has them. Each is optional: without it,
  // the tab says it needs an engine.
  let recordedPlayground = $state<PlaygroundRecording | null>(null);
  async function loadRecorded(): Promise<void> {
    const get = async (name: string) => {
      try {
        const r = await fetch(`./${name}`);
        return r.ok ? ((await r.json()) as unknown) : null;
      } catch {
        return null;
      }
    };
    const [c, p] = await Promise.all([get("chat.json"), get("playground.json")]);
    const conversation = parseChatRecording(c);
    if (conversation) chat.replay(conversation);
    recordedPlayground = parsePlaygroundRecording(p);
  }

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

  // Chat asks for prefill progress only from an engine that reports it (viewer API 1.5 on).
  $effect(() => {
    const [major, minor] = live.schema.split(".").map(Number);
    chat.progress = major === 1 && (minor ?? 0) >= 5;
  });

  onMount(() => {
    loadTheme();
    if (!DEMO) chat.load();
    const token = takeToken();
    readHash();
    checkGallery();
    addEventListener("hashchange", readHash);
    addEventListener("hashchange", checkGallery);
    if (DEMO) {
      void playDemo();
      void loadRecorded();
    }
    else void live.start(token);
    return () => {
      removeEventListener("hashchange", readHash);
      removeEventListener("hashchange", checkGallery);
      live.stop();
    };
  });
</script>

<svelte:window onkeydown={keys} />

<a class="skip" href="#main">Skip to content</a>
{#if gallery && Gallery}
  {#await Gallery then G}<G.default />{/await}
{:else}
<Header />
{#if perfRequested(window.location)}<PerfReadout />{/if}
<SystemStrip />
<AlarmBanner />
{#if DEMO}
  <Demo source={recording?.note ?? "requests a real engine served"} restart={() => recording && live.replay(recording)} />
  {#if demoProblem}<div class="frame"><p class="problem" role="alert">{demoProblem}</p></div>{/if}
{/if}
{#if live.engine?.access === "token"}
  <p class="shared" role="note">
    <span class="frame"><b>Shared on your network.</b> Anyone who can open this page sees every request's prompts and replies, from every client. The link changes when the engine restarts.</span>
  </p>
{/if}
<main id="main" tabindex="-1" bind:this={main}>
  {#key route.tab}
    <div class="frame view" in:swap>
      {#if route.tab === "overview"}
        <Overview />
      {:else if live.connection === "replay" && route.tab === "playground" && recordedPlayground}
        <RecordedPlayground rec={recordedPlayground} />
      {:else if live.connection === "replay" && ((route.tab === "chat" && !chat.recorded) || route.tab === "playground")}
        <NeedsEngine />
      {:else if route.tab === "chat"}
        <Chat />
      {:else if route.tab === "playground"}
        <Playground />
      {:else if route.tab === "requests"}
        <Requests />
      {:else}
        <Monitors />
      {/if}
    </div>
  {/key}
</main>
<Tour />
<Shortcuts />
<nav class="bottom" aria-label="Areas">
  {#each TABS as tab (tab)}
    <a href="#/{tab}" class:on={route.tab === tab} aria-current={route.tab === tab ? "page" : undefined}>{TAB_NAMES[tab]}</a>
  {/each}
</nav>
{/if}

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
    padding: 6px 0;
    font-size: var(--t-meta);
    color: var(--ink-2);
    background: var(--surface);
    border-bottom: 1px solid var(--line);
  }
  .shared b {
    color: var(--ink);
    font-weight: 600;
  }
  .shared .frame {
    display: block;
  }
  main:focus {
    outline: none;
  }
  main {
    min-height: calc(100vh - 120px);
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
      font-size: var(--t-meta);
      color: var(--ink-2);
      text-decoration: none;
      border-top: 2px solid transparent;
      transition: color var(--quick) var(--ease-out), border-color var(--quick) var(--ease-out);
    }
    .bottom a.on {
      color: var(--ink);
      border-top-color: var(--accent);
    }
  }
</style>
