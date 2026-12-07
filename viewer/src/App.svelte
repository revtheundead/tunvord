<script lang="ts">
  import { onMount } from "svelte";
  import Chat from "./components/Chat.svelte";
  import Header from "./components/Header.svelte";
  import Inspect from "./components/Inspect.svelte";
  import Overview from "./components/Overview.svelte";
  import Placeholder from "./components/Placeholder.svelte";
  import Playground from "./components/Playground.svelte";
  import SystemStrip from "./components/SystemStrip.svelte";
  import { live, loadTheme, readHash, route, TAB_NAMES, TABS, takeToken } from "./lib/app.svelte";

  onMount(() => {
    loadTheme();
    const token = takeToken();
    readHash();
    addEventListener("hashchange", readHash);
    void live.start(token);
    return () => {
      removeEventListener("hashchange", readHash);
      live.stop();
    };
  });
</script>

<a class="skip" href="#main">Skip to content</a>
<Header />
<SystemStrip />
{#if live.engine?.access === "token"}
  <p class="shared" role="note">
    <b>Shared on your network.</b> Anyone who can open this page sees every request's prompts and replies, from every client. The link changes when the engine restarts.
  </p>
{/if}
<main id="main" tabindex="-1">
  {#if route.tab === "overview"}
    <Overview />
  {:else if route.tab === "chat"}
    <Chat />
  {:else if route.tab === "playground"}
    <Playground />
  {:else if route.tab === "inspect"}
    <Inspect />
  {:else}
    <Placeholder />
  {/if}
</main>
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
