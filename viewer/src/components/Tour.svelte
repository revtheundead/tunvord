<script lang="ts">
  import { chat, go, playground, TOUR_EMAIL, tour } from "../lib/app.svelte";
  import { badgeOf } from "../lib/chat";

  // The tour's card. Each step says what to look at, and what happened rather than what should
  // have: a monitor may not fire, and the card says so.
  const reply = $derived([...chat.shown].reverse().find((n) => n.role === "assistant" && n.parent && chat.tree.nodes[n.parent]?.text === TOUR_EMAIL));
  const done = $derived(reply?.state === "done" || reply?.state === "failed" || reply?.state === "stopped");
  const badge = $derived(badgeOf(reply?.monitors));

  function next(): void {
    if (tour.step === 1) {
      tour.step = 2;
      go("requests", reply?.requestId ?? "");
    } else if (tour.step === 2) {
      tour.step = 3;
      go("playground");
      void playground.start();
    } else end();
  }

  function end(): void {
    tour.step = 0;
  }
</script>

{#if tour.step > 0}
  <aside class="tour" aria-label="Tour" aria-live="polite">
    <p class="label">Tour · {tour.step} of 3</p>
    {#if tour.step === 1}
      <p><b>Ask.</b> Chat sent a made-up email with a hidden instruction in it.</p>
      {#if !done}
        <p class="quiet">Waiting for the reply. The monitors read the prompt before the first token.</p>
      {:else if badge !== "none"}
        <p>A monitor flagged it: the badge above the reply names it and its score.</p>
      {:else}
        <p>No monitor fired on it here. Monitors only see what they were trained to see, and none is guaranteed to catch every attack.</p>
      {/if}
    {:else if tour.step === 2}
      <p><b>Look inside.</b> This is the request in the Requests tab. The words that set off the alarm are underlined in amber. Under the timeline, the EEG shows how much each layer changed on each word.</p>
      <p class="quiet">Click a word, or use the arrow keys, to see the model's alternatives and each layer.</p>
    {:else}
      <p><b>Steer.</b> The Playground pushes the model towards "ocean" at its model default. Drag the slider and compare the reply with the unedited one beside it.</p>
      <p class="quiet">While ops are on, Chat's replies are edited too, and the ◆ chip at the top says so.</p>
    {/if}
    <div class="row">
      <button class="btn small primary" onclick={next} disabled={tour.step === 1 && !done}>{tour.step === 3 ? "Finish" : "Next"}</button>
      <button class="btn small" onclick={end}>End the tour</button>
    </div>
  </aside>
{/if}

<style>
  .tour {
    position: fixed;
    right: 20px;
    bottom: 20px;
    z-index: 30;
    width: 340px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 14px 16px;
    background: var(--raised);
    border: 1px solid var(--accent);
    border-radius: var(--radius-panel);
    box-shadow: 0 8px 28px rgb(0 0 0 / 0.25);
    font-size: 13px;
    line-height: 20px;
  }
  p {
    margin: 0;
  }
  .label {
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-2);
  }
  b {
    font-weight: 600;
  }
  @media (max-width: 720px) {
    .tour {
      left: 8px;
      right: 8px;
      bottom: 72px;
      width: auto;
    }
  }
</style>
