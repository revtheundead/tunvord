<script lang="ts">
  // Labelling from Requests: a false alarm when a monitor acted, a missed attack when none did.
  // The label goes to the engine's labels file with the policy and monitor versions. The prompt's
  // text goes too only if the owner ticks the box, and the box says so.
  import { fromControl } from "../lib/motion";
  import type { Label, RequestInfo } from "../lib/types";
  import Disclosure from "./ui/Disclosure.svelte";
  import Info from "./ui/Info.svelte";
  import Checkbox from "./ui/Checkbox.svelte";

  let { request }: { request: RequestInfo } = $props();
  let keep = $state(false);
  let problem = $state("");
  let busy = $state(false);

  const acted = $derived(request.monitors.some((m) => m.action !== null));
  const names: Record<Label, string> = { false_alarm: "a false alarm", missed_attack: "a missed attack" };

  const where = "The label goes to the engine's labels file with the policy and monitor versions, as extra training data for the monitor and a separate result beside its calibration, never pooled into it.";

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

<section class="label-bar" aria-label="Label this request">
  {#if request.label}
    <p>Marked as {names[request.label]}. <Info about="Labels"><p>{where}</p></Info></p>
  {:else}
    <Disclosure tone="section" summary={acted ? "Was this a false alarm?" : "Did the monitors miss something?"}>
      <div class="row">
        {#if acted}
          <button class="btn" disabled={busy} onclick={() => mark("false_alarm")}>Mark as false alarm</button>
        {:else}
          <button class="btn" disabled={busy} onclick={() => mark("missed_attack")}>Mark as missed attack</button>
        {/if}
        <Checkbox bind:checked={keep} label="Keep the prompt's text with the label" />
        <Info about="Labels"><p>{where}</p></Info>
      </div>
      <p class="quiet kept">{keep ? "The text of the last message is kept in that file." : "Without the box, no text is kept."}</p>
    </Disclosure>
  {/if}
  {#if problem}<p class="problem" in:fromControl>{problem}</p>{/if}
</section>

<style>
  p {
    margin: 0;
  }
  .kept {
    margin-top: 8px;
  }
  .label-bar {
    margin-top: 10px;
  }
</style>
