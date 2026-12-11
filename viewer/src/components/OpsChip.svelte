<script lang="ts">
  import { chat, live, playground } from "../lib/app.svelte";
  import { describe, editsPrompt, type Op } from "../lib/ops";
  import { origin } from "../lib/motion";
  import Swap from "./ui/Swap.svelte";

  // Shown whenever the Playground's ops apply to Chat, on every screen, so Chat never runs edited
  // without saying so. It opens a sheet: the ops, where they apply, the monitors they affect.
  let open = $state(false);
  let button = $state<HTMLButtonElement | null>(null);
  const ops = $derived(chat.ops(playground));
  const promptEdited = $derived(editsPrompt(ops));

  function title(op: Op): string {
    if (op.kind === "concept") return `concept · ${op.concept.name}`;
    if (op.kind === "neurons") return `neurons · ${op.concept.name}`;
    return "transplant";
  }

  function close(): void {
    open = false;
    button?.focus();
  }

  function keys(e: KeyboardEvent): void {
    if (open && e.key === "Escape") {
      e.stopPropagation();
      close();
    }
  }
</script>

<svelte:window onkeydown={keys} />

{#if ops.length}
  <div class="wrap" in:origin>
    <button class="chip" bind:this={button} aria-expanded={open} aria-controls="ops-sheet" onclick={() => (open = !open)}>
      <span class="shape" aria-hidden="true">◆</span>
      <span class="name">{playground.name} ·</span> <span class="mono"><Swap value={ops.length} /></span>
      {ops.length === 1 ? "op" : "ops"} on
    </button>
    {#if open}
      <div id="ops-sheet" class="sheet" role="dialog" aria-label="Ops on Chat">
        <p class="label">◆ {playground.name}, in this order</p>
        <ol>
          {#each ops as op (op.id)}
            <li><b>{title(op)}</b> <span class="mono">{describe(op)}</span></li>
          {/each}
        </ol>
        <p>They apply to Chat only. API clients send their own ops, and the Playground compares on its own prompt.</p>
        {#if live.monitors.length}
          {#if promptEdited}
            <p><span class="shape" aria-hidden="true">◇</span> {live.monitors.map((m) => m.name).join(", ")}: uncalibrated under intervention, because an op edits prompt positions. Actions still run.</p>
          {:else}
            <p>The monitors read the prompt, which these ops leave as it is, so they stay calibrated.</p>
          {/if}
        {/if}
        <div class="row">
          <button
            class="btn small"
            onclick={() => {
              chat.useOps = false;
              chat.save();
              close();
            }}>Turn off for Chat</button>
          <a class="btn small linkbtn" href="#/playground" onclick={() => (open = false)}>Open the Playground</a>
          <button class="btn small" onclick={close}>Close</button>
        </div>
      </div>
    {/if}
  </div>
{/if}

<style>
  .wrap {
    position: relative;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 28px;
    padding: 0 10px;
    border: 1px solid var(--accent);
    border-radius: var(--radius-chip);
    background: transparent;
    color: var(--ink);
    font: inherit;
    font-size: 12px;
    cursor: pointer;
  }
  .sheet {
    position: absolute;
    right: 0;
    top: 36px;
    z-index: 20;
    width: 360px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding: 14px 16px;
    background: var(--raised);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-panel);
    box-shadow: 0 8px 28px rgb(0 0 0 / 0.25);
    font-size: 13px;
    line-height: 20px;
  }
  .sheet p {
    margin: 0;
  }
  .label {
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-2);
  }
  ol {
    margin: 0;
    padding-left: 18px;
  }
  b {
    font-weight: 500;
  }
  .linkbtn {
    display: inline-flex;
    align-items: center;
    text-decoration: none;
  }
  @media (max-width: 720px) {
    .sheet {
      position: fixed;
      left: 0;
      right: 0;
      top: auto;
      bottom: 64px;
      width: auto;
      border-radius: var(--radius-panel) var(--radius-panel) 0 0;
    }
    .chip {
      min-height: 44px;
    }
    .name {
      display: none;
    }
  }
</style>
