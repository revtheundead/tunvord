<script lang="ts">
  import { route, TAB_NAMES } from "../lib/app.svelte";

  // Chat and the Playground run the model, so a recording can't show them working.
  const what: Record<string, string> = {
    chat: "Chat sends your message to the model and tints its reply by confidence, word by word. Click a word to see what it nearly said, and continue from there as a branch.",
    playground: "The Playground edits the model's activations while it runs: a concept slider, chosen neurons, or a transplant from another prompt, with the reply beside the unedited one.",
  };
</script>

<div class="page">
  <section class="card">
    <h1>{TAB_NAMES[route.tab]} needs a running engine</h1>
    <p>{what[route.tab]}</p>
    <p>This page is a recording, so nothing here can run the model. Start tunvord on your own machine to try it: Overview, Requests and Monitors show what the recording captured.</p>
    <a href="#/overview">Back to Overview</a>
  </section>
</div>

<style>
  .page {
    max-width: 760px;
  }
  h1 {
    margin: 0;
    font-size: 20px;
    font-weight: 600;
  }
  p {
    margin: 0;
    font-size: 15px;
    line-height: 24px;
  }
</style>
