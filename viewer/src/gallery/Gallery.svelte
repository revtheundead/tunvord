<script lang="ts">
  // Every component in every state, for review: #/gallery in the dev server and the gallery build.
  // Never in the engine's or the demo's bundle. "Side by side" shows both themes at once through
  // scoped tokens; Dark and Light show one at full width.
  import Segmented from "../components/ui/Segmented.svelte";
  import Sheet from "./Sheet.svelte";

  type View = "dark" | "light" | "both";
  const fromHash = (): View => {
    const v = location.hash.split("/")[2];
    return v === "dark" || v === "light" || v === "both" ? v : "both";
  };
  let view = $state<View>(fromHash());
  function choose(v: View): void {
    history.replaceState(null, "", `#/gallery/${v}`);
  }
</script>

<div class="gallery" data-theme-scope={view === "both" ? undefined : view}>
  <header class="top" data-theme-scope={view === "both" ? "dark" : undefined}>
    <div>
      <p class="label">Review only · not in any shipped bundle</p>
      <h1>tunvord viewer components</h1>
    </div>
    <Segmented
      label="Theme"
      bind:value={view}
      options={[
        { value: "both", label: "Side by side" },
        { value: "dark", label: "Dark" },
        { value: "light", label: "Light" },
      ]}
      onchange={choose} />
    <a class="btn" href="#/overview">Back to the viewer</a>
  </header>
  {#if view === "both"}
    <div class="both">
      <section data-theme-scope="dark" class="col" aria-label="Dark theme"><Sheet theme="dark" /></section>
      <section data-theme-scope="light" class="col" aria-label="Light theme"><Sheet theme="light" /></section>
    </div>
  {:else}
    <section class="col single" aria-label="{view} theme"><Sheet theme={view} /></section>
  {/if}
</div>

<style>
  .gallery {
    min-height: 100vh;
    background: var(--bg);
    color: var(--ink);
  }
  .top {
    position: sticky;
    top: 0;
    z-index: 10;
    display: flex;
    align-items: center;
    gap: 20px;
    padding: 12px 28px;
    background: var(--surface);
    color: var(--ink);
    border-bottom: 1px solid var(--line);
  }
  .top > div {
    flex: 1;
  }
  h1 {
    margin: 0;
    font-size: var(--t-title);
    font-weight: 600;
  }
  .label {
    margin: 0;
  }
  .both {
    display: grid;
    grid-template-columns: 1fr 1fr;
  }
  .col {
    background: var(--bg);
    color: var(--ink);
    padding: 24px 28px 64px;
    min-width: 0;
  }
  .single {
    max-width: 1100px;
    margin: 0 auto;
  }
  @media (max-width: 1100px) {
    .both {
      grid-template-columns: 1fr;
    }
  }
</style>
