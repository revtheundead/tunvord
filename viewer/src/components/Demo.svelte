<script lang="ts">
  import { live } from "../lib/app.svelte";
  import { parseRecording } from "../lib/recording";

  // The static demo's note: what this page is, the platforms tunvord runs on, and a way to play a
  // recording of your own.
  let { source, restart }: { source: string; restart: () => void } = $props();
  let problem = $state<string | null>(null);

  async function open(e: Event): Promise<void> {
    const file = (e.currentTarget as HTMLInputElement).files?.[0];
    if (!file) return;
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
  <p>
    <b>A recorded session, replayed in your browser.</b> No model runs here: these are {source}, with made-up prompts. tunvord itself runs on
    <b>Linux x86-64 and arm64</b>, and on <b>Windows through WSL</b>, as one static binary that serves the model and this viewer.
    <a href="https://github.com/revtheundead/tunvord">Get tunvord</a>.
  </p>
  <div class="row">
    {#if live.replaying}
      <span class="quiet">{live.replaying.done ? "Replay finished." : `Replaying: ${live.replaying.at} of ${live.replaying.of} events.`}</span>
    {/if}
    <button class="btn small" onclick={restart}>Play from the start</button>
    <label class="btn small file">Open a recording… <input type="file" accept=".json,application/json" onchange={open} /></label>
  </div>
  {#if problem}<p class="problem">{problem}</p>{/if}
</section>

<style>
  .demo {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 10px 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--line);
    font-size: 13px;
    line-height: 20px;
  }
  p {
    margin: 0;
  }
  b {
    font-weight: 600;
  }
  .file {
    display: inline-flex;
    align-items: center;
    position: relative;
    overflow: hidden;
  }
  .file input {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
  }
</style>
