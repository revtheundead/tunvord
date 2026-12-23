<script lang="ts">
  import { fromControl } from "../lib/motion";
  import { live } from "../lib/app.svelte";
  import { parseRecording } from "../lib/recording";
  import Button from "./ui/Button.svelte";
  import FileButton from "./ui/FileButton.svelte";

  // The static demo's note: what this page is, the platforms tunvord runs on, and a way to play a
  // recording of your own.
  let { source, restart }: { source: string; restart: () => void } = $props();
  let problem = $state<string | null>(null);

  async function open(file: File): Promise<void> {
    try {
      const rec = parseRecording(JSON.parse(await file.text()));
      if (typeof rec === "string") throw new Error(rec);
      problem = null;
      live.replay(rec);
    } catch (err) {
      problem = `Couldn't play that file: ${(err as Error).message}.`;
    }
  }
</script>

<section class="demo" aria-label="About this demo">
  <div class="frame inner">
    <span class="mark shape" aria-hidden="true">◎</span>
    <p class="what">
      <b>A recorded session, replayed in your browser.</b> No model runs here: these are {source}, with made-up prompts.{" "}<span>tunvord itself runs on
      <b>Linux x86-64 and arm64</b>, and on <b>Windows through WSL</b>, as one static binary that serves the model and this viewer.</span>
      <a href="https://github.com/revtheundead/tunvord">Get tunvord</a>.
    </p>
    <div class="row acts">
      {#if live.replaying}
        <span class="quiet">{live.replaying.done ? "Replay finished." : `Replaying: ${live.replaying.at} of ${live.replaying.of} events.`}</span>
      {/if}
      <Button size="sm" onclick={restart}>Play from the start</Button>
      <FileButton size="sm" label="Open a recording…" accept=".json,application/json" onfile={open} />
    </div>
    {#if problem}<p class="problem" in:fromControl>{problem}</p>{/if}
  </div>
</section>

<style>
  .demo {
    background: color-mix(in srgb, var(--phthalo) 55%, var(--surface));
    border-bottom: 1px solid var(--line);
  }
  .inner {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px 16px;
    padding-block: 9px;
    font-size: var(--t-meta);
    line-height: 1.5;
  }
  .mark {
    color: var(--accent);
    font-size: 15px;
  }
  .what {
    margin: 0;
    flex: 1 1 520px;
    color: var(--ink);
  }
  .acts {
    margin-left: auto;
  }
  b {
    font-weight: 600;
  }
  @media (max-width: 720px) {
    .mark {
      display: none;
    }
  }
</style>
