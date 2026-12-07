<script lang="ts">
  // Labelling from Inspect: a false alarm when a monitor acted, a missed attack when none did.
  // The label goes to the engine's labels file with the policy and monitor versions. The prompt's
  // text goes too only if the owner ticks the box, and the box says so.
  import type { Label, RequestInfo } from "../lib/types";

  let { request }: { request: RequestInfo } = $props();
  let keep = $state(false);
  let problem = $state("");
  let busy = $state(false);

  const acted = $derived(request.monitors.some((m) => m.action !== null));
  const names: Record<Label, string> = { false_alarm: "a false alarm", missed_attack: "a missed attack" };

  async function mark(label: Label): Promise<void> {
    busy = true;
    problem = "";
    try {
      const r = await fetch("/v1/viewer/labels", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: request.id, label, keep_text: keep }),
      });
      const j = (await r.json().catch(() => ({}))) as { error?: { message?: string } };
      if (!r.ok) throw new Error(j.error?.message ?? `the engine answered ${r.status}`);
    } catch (e) {
      problem = (e as Error).message;
    } finally {
      busy = false;
    }
  }
</script>

<section class="card" aria-label="Label this request">
  <p class="label">Label</p>
  {#if request.label}
    <p>Marked as {names[request.label]}. The label is in the engine's labels file, for retraining the monitor. It is never pooled into calibration.</p>
  {:else}
    <div class="row">
      {#if acted}
        <button class="btn" disabled={busy} onclick={() => mark("false_alarm")}>Mark as false alarm</button>
      {:else}
        <button class="btn" disabled={busy} onclick={() => mark("missed_attack")}>Mark as missed attack</button>
      {/if}
      <label class="keep"><input type="checkbox" bind:checked={keep} /> Keep the prompt's text with the label</label>
    </div>
    <p class="quiet">
      The label goes to the engine's labels file with the policy and monitor versions, as extra training data for the monitor and a separate result beside its calibration, never pooled into it.
      {keep ? "The text of the last message is kept in that file." : "Without the box, no text is kept."}
    </p>
  {/if}
  {#if problem}<p class="problem">{problem}</p>{/if}
</section>

<style>
  p {
    margin: 0;
  }
  .label {
    margin: 0;
  }
  .keep {
    font-size: 13px;
    display: inline-flex;
    gap: 6px;
    align-items: center;
    min-height: 32px;
  }
</style>
