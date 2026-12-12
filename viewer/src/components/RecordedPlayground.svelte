<script lang="ts">
  import { firstDifference, wordAt } from "../lib/ops";
  import { nearest, stepTo, type PlaygroundRecording } from "../lib/recorded";
  import { bands } from "../lib/zones";
  import { swap } from "../lib/motion";
  import Markdown from "./Markdown.svelte";
  import Segmented from "./ui/Segmented.svelte";
  import Slider from "./ui/Slider.svelte";
  import Chip from "./ui/Chip.svelte";

  // The demo's Playground: replies an engine gave at fixed slider stops, shown beside the unedited
  // reply. Dragging picks the recorded stop nearest the slider and says which; nothing is
  // generated or blended here.
  let { rec }: { rec: PlaygroundRecording } = $props();

  // A recording doesn't change once loaded, so its first op and defaults seed the state once.
  // svelte-ignore state_referenced_locally
  let kind = $state(rec.ops[0]!.kind);
  const op = $derived(rec.ops.find((o) => o.kind === kind) ?? rec.ops[0]!);
  // The slider's value per op, starting at each op's default.
  // svelte-ignore state_referenced_locally
  const values = $state<Record<string, number>>(Object.fromEntries(rec.ops.map((o) => [o.kind, o.control.default])));
  const shownReply = $derived(nearest(op.replies, values[op.kind] ?? op.control.default));
  const diff = $derived(firstDifference(op.unedited.text, shownReply.text));
  const stops = $derived(op.replies.map((r) => r.value));
  const fmt = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(2)).replace("-", "−");
  const date = $derived(rec.recorded.slice(0, 10));

  // The slider reports a key press twice (input, then commit): the second must not step again.
  let last: { kind: string; v: number } | null = null;
  function set(v: number): void {
    if (last && last.kind === op.kind && last.v === v) return;
    last = { kind: op.kind, v };
    const now = values[op.kind] ?? op.control.default;
    values[op.kind] = stepTo(stops, now, v, (op.control.max - op.control.min) / 20);
  }
</script>

<div class="page recorded-pg">
  <section class="card intro">
    <div class="row">
      <h1 class="grow">Playground, recorded</h1>
      <Chip glyph="●">recorded on {rec.model}</Chip>
    </div>
    <p>
      An op edits the model's activations while it answers. These replies were recorded from <b>{rec.model}</b> on a laptop CPU on <span class="mono">{date}</span>, one at each marked slider stop, {rec.decoding}. <b>No model runs in this page:</b> moving the slider shows the reply recorded at the nearest stop, and says which.
    </p>
    <Segmented label="Op" value={kind} onchange={(v) => (kind = v)} options={rec.ops.map((o) => ({ value: o.kind, label: o.title.split(" · ")[0]! }))} />
  </section>

  {#key op.kind}
    <section class="card op" in:swap aria-label={op.title}>
      <h2>{op.title}</h2>
      <p class="meta">It {op.what}. Prompt: <span class="prompt">“{op.prompt}”</span>{#if op.source}{" "}· source: <span class="prompt">“{op.source}”</span>{/if}</p>
      <div class="control">
        <Slider
          label={op.control.label}
          value={values[op.kind]}
          min={op.control.min}
          max={op.control.max}
          step={(op.control.max - op.control.min) / 200}
          defaultValue={op.control.default}
          defaultLabel="default"
          zones={op.control.zones ? bands(op.control.zones, op.control.min, op.control.max) : undefined}
          format={fmt}
          oninput={set}
          oncommit={set}
        />
        <p class="stops meta" aria-label="Recorded stops">
          Recorded at
          {#each stops as v, i (v)}<button class="stop mono" class:on={v === shownReply.value} aria-pressed={v === shownReply.value} onclick={() => (values[op.kind] = v)}>{fmt(v)}</button>{i < stops.length - 1 ? " " : ""}{/each}
        </p>
        <p class="meta">{op.control.unit}{#if op.control.zones}. Hatched: where a judge found fewer than half the outputs fluent.{/if}</p>
      </div>
      <div class="compare">
        <div class="side">
          <p class="label">Unedited</p>
          <div class="said"><Markdown text={op.unedited.text} /></div>
        </div>
        <div class="side edited">
          <p class="label edited-l">◆ Recorded at <span class="as-is">{op.control.label.toLowerCase()}</span> <span class="mono">{fmt(shownReply.value)}</span></p>
          {#key shownReply.value}
            <div class="said" in:swap>
              {#if diff !== null && diff < shownReply.text.length}
                {@const [b, e] = wordAt(shownReply.text, diff)}
                <Markdown text={shownReply.text} starts={[0, b, e]}>{#snippet piece(i, t)}{#if i === 1}<mark class="diff" title="first difference from the unedited reply">{t}</mark>{:else}{t}{/if}{/snippet}</Markdown>
              {:else}
                <Markdown text={shownReply.text} />
              {/if}
            </div>
          {/key}
          {#if diff === null}<p class="meta">The same as the unedited reply.</p>{/if}
        </div>
      </div>
      <p class="meta">Greedy decoding, so any difference comes from the op. The first word that differs is marked.</p>
    </section>
  {/key}
</div>

<style>
  .recorded-pg {
    display: grid;
    gap: var(--gap);
  }
  h1 {
    margin: 0;
    font-size: var(--t-hero);
  }
  h2 {
    margin: 0 0 4px;
    font-size: var(--t-title);
  }
  .intro p {
    max-width: 80ch;
  }
  .prompt {
    color: var(--ink);
  }
  .control {
    margin: 18px 0;
    max-width: 760px;
  }
  .stops {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    align-items: center;
    margin: 10px 0 4px;
  }
  .stop {
    border: 1px solid var(--line);
    background: transparent;
    color: var(--ink-2);
    border-radius: var(--radius-chip);
    padding: 1px 6px;
    font-size: 12px;
    cursor: pointer;
    min-height: 24px;
  }
  .stop:hover {
    border-color: var(--line-strong);
    color: var(--ink);
  }
  .stop.on {
    background: var(--phthalo-wash, color-mix(in srgb, var(--accent) 18%, transparent));
    border-color: var(--accent);
    color: var(--ink);
  }
  .compare {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  @media (max-width: 720px) {
    .compare {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  .side {
    border: 1px solid var(--line);
    border-radius: var(--radius-card, 10px);
    padding: 12px 14px;
    background: var(--bg);
    min-height: 140px;
  }
  .side.edited {
    border-color: color-mix(in srgb, var(--accent) 45%, var(--line));
  }
  .label {
    margin: 0 0 6px;
  }
  .said {
    font-size: var(--t-read);
    line-height: 1.6;
  }
  .diff {
    background: color-mix(in srgb, var(--focus) 22%, transparent);
    color: inherit;
    border-radius: 2px;
  }
  /* Labels are upper-cased; a symbol such as α must keep its case, or it reads as a Latin A. */
  .as-is {
    text-transform: none;
  }
</style>
