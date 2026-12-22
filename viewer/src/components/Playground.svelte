<script lang="ts">
  import { onMount } from "svelte";
  import { live, playground as pg } from "../lib/app.svelte";
  import type { Zones } from "../lib/playground.svelte";
  import { describe, editsPrompt, firstDifference, OCEAN, PROMPTS, wordAt, type Op } from "../lib/ops";
  import BadgeChip from "./BadgeChip.svelte";
  import Markdown from "./Markdown.svelte";
  import Button from "./ui/Button.svelte";
  import Disclosure from "./ui/Disclosure.svelte";
  import Info from "./ui/Info.svelte";
  import EmptyState from "./ui/EmptyState.svelte";
  import FileButton from "./ui/FileButton.svelte";
  import NumberField from "./ui/NumberField.svelte";
  import Progress from "./ui/Progress.svelte";
  import Segmented from "./ui/Segmented.svelte";
  import Select from "./ui/Select.svelte";
  import Slider from "./ui/Slider.svelte";
  import TextField from "./ui/TextField.svelte";
  import Toggle from "./ui/Toggle.svelte";
  import { bands } from "../lib/zones";
  import { fromControl, glide, grow, leave, origin, rise, swap } from "../lib/motion";

  onMount(() => void pg.start());

  const about = $derived(pg.about);
  const current = $derived(pg.op(pg.selected));
  const onCount = $derived(pg.ops.filter((o) => o.on).length);
  const promptEdited = $derived(editsPrompt(pg.ops));
  // Whether the served model is smaller than the smallest size an op is known to work on.
  function smallerThan(model: string, from: string | null): boolean {
    const size = (name: string | null) => Number(/(\d+(?:\.\d+)?)B$/.exec(name ?? "")?.[1] ?? NaN);
    return from !== null && size(model) < size(from);
  }
  const diff = $derived(pg.edited.state === "done" || pg.edited.state === "streaming" ? firstDifference(pg.unedited.text, pg.edited.text) : null);
  const measuredHere = $derived(about?.defaults.measured_here ?? false);
  const NAMES: Record<Op["kind"], string> = { concept: "Concept", neurons: "Neurons", transplant: "Transplant" };

  // A slider gives a percentage-style range, but the field takes any number: strength has no clamps.
  function strength(op: Op, value: number, release: boolean): void {
    if (!Number.isFinite(value)) return;
    if (op.kind === "transplant") op.alpha = value;
    else op.strength = value;
    pg.changed();
    pg.schedule(!release);
  }
  function relayer(op: Op, value: number): void {
    if (!about || op.kind === "neurons" || !Number.isInteger(value) || value < 0 || value >= about.layers) return;
    op.layer = value;
    if (op.kind === "concept") {
      op.direction = undefined;
      op.norm = undefined;
    } else if (op.kind === "transplant") {
      op.prepared = undefined;
    }
    pg.changed();
    void pg.prepare(op).then(() => pg.run(false));
  }
  function retoggle(op: Op): void {
    op.on = !op.on;
    pg.changed();
    pg.run(false);
  }
  function keymove(e: KeyboardEvent, op: Op): void {
    if (e.altKey && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
      e.preventDefault();
      pg.move(op.id, e.key === "ArrowUp" ? -1 : 1);
    }
  }

  let defining = $state(false);
  let newName = $state("");
  let newExamples = $state("");
  let newTwins = $state("");
  function define(op: Op): void {
    if (op.kind === "transplant") return;
    const examples = newExamples.split("\n").map((s) => s.trim()).filter(Boolean);
    const twins = newTwins.split("\n").map((s) => s.trim()).filter(Boolean);
    if (examples.length < 2 || twins.length < 2) {
      pg.problem = "A concept needs at least two example sentences and two twins: the same sentences without the concept.";
      return;
    }
    op.concept = { name: newName.trim() || "my concept", examples, twins };
    if (op.kind === "concept") {
      op.direction = undefined;
      op.norm = undefined;
    } else {
      op.neurons = [];
    }
    defining = false;
    pg.changed();
    void pg.prepare(op).then(() => pg.run(false));
  }

  let ownPrompt = $state(false);
  // What "Advanced" holds, in a few words, so a folded setting is never a hidden one.
  const settings = $derived(
    !current ? "" : current.kind === "concept" ? `layer ${current.layer} · ${current.scope === "generated" ? "generated tokens only" : "all tokens"}` : current.kind === "neurons" ? `${current.count} neurons · ${current.mode} · ${Math.round(current.fraction * 100)}% of tokens` : `layer ${current.layer} · alignment`,
  );

  let exportUrl = $state<string | null>(null);
  async function save(): Promise<void> {
    const sha = await pg.store();
    exportUrl = sha ? `/v1/tunvord/behaviours/${sha}` : null;
  }
  async function exportFile(): Promise<void> {
    const sha = pg.dirty || !pg.savedSha ? await pg.store() : pg.savedSha;
    if (!sha) return;
    const a = document.createElement("a");
    a.href = `/v1/tunvord/behaviours/${sha}`;
    a.download = `${pg.name.replace(/[^\w.-]+/g, "-") || "behaviour"}.safetensors`;
    a.click();
  }
  function useConcept(op: Op, which: string): void {
    if (op.kind === "transplant") return;
    if (which === "define") {
      defining = true;
      return;
    }
    defining = false;
    if (which === "ocean" && op.concept !== OCEAN) {
      op.concept = OCEAN;
      if (op.kind === "concept") op.direction = undefined;
      else op.neurons = [];
      void pg.prepare(op).then(() => pg.run(false));
    }
  }
  const presets = $derived([...PROMPTS.map((p) => ({ value: p, label: p })), ...(PROMPTS.includes(pg.prompt) ? [] : [{ value: pg.prompt, label: pg.prompt }])]);
</script>

<div class="page playground">
  <!-- The page's one question: what does this edit do? The slider and the two replies answer it. -->
  <div class="top">
    <h1 class="answer grow">What does <span class="edited">{current ? `${current.kind === "concept" ? "" : current.kind === "neurons" ? "pushing neurons for " : "a transplant"}${current.kind === "transplant" ? "" : current.concept.name}` : "an edit"}</span> do to the reply?</h1>
    <span class="files">
      {#if pg.dirty}<span class="meta"><span class="dot" aria-hidden="true">●</span> unsaved</span>{:else if pg.savedSha}<span class="meta">saved</span>{/if}
      <Button size="sm" onclick={save}>Save</Button>
    </span>
    {#if exportUrl}<span class="sr" role="status">Saved.</span>{/if}
  </div>
  {#if pg.problem}
    <p class="problem" role="alert" in:fromControl>{pg.problem}</p>
  {/if}

  <section class="card lead" aria-label="The edit and what it changes">
    {#if !about}
      <p class="quiet">{pg.problem ? "" : "Reading the engine's ops…"}</p>
    {:else if !current}
      <EmptyState title="No op selected" glyph="◆">Add or pick one under Ops.</EmptyState>
    {:else}
      {#key current.id}
      <div class="fields" in:swap>
        {#if current.kind !== "transplant"}
          {@const op = current}
          <div class="row">
            <Segmented
              label="Concept"
              value={defining ? "define" : op.concept.name === OCEAN.name ? "ocean" : "custom"}
              options={[
                { value: "ocean", label: "ocean" },
                ...(op.concept.name !== OCEAN.name ? [{ value: "custom", label: op.concept.name }] : []),
                { value: "define", label: "Define new…" },
              ]}
              onchange={(v) => useConcept(op, v)} />
            <Info about="This concept">
              <p>Built from {op.concept.examples.length} example sentences against {op.concept.twins.length} twins: the same sentences without the concept.</p>
              <p>Works from: {about.smallest_size[op.kind] ?? "not yet measured"}{#if smallerThan(about.base_model, about.smallest_size[op.kind])}; this is {about.base_model}, so it may do little{/if}.</p>
              {#if !measuredHere}<p>Defaults were measured on {about.defaults.measured_on}, not on {about.base_model}.</p>{/if}
            </Info>
          </div>
          {#if defining}
            <div class="define" transition:grow>
              <TextField label="Name" bind:value={newName} placeholder="e.g. formal" />
              <TextField label="Examples, one per line" multiline rows={4} bind:value={newExamples} placeholder="Sentences that show the concept" />
              <TextField label="Twins, one per line" multiline rows={4} bind:value={newTwins} placeholder="The same sentences, without it" />
              <div><Button variant="primary" onclick={() => define(op)}>Compute the direction</Button></div>
            </div>
          {/if}
        {:else}
          {@const op = current}
          <TextField label="Source prompt" bind:value={op.source} hint="Its thoughts at the layer are blended into the target, the prompt below. This edits prompt positions." onchange={() => { op.prepared = undefined; pg.changed(); pg.run(false); }} />
        {/if}
        {#if current.kind === "concept"}
          {@const op = current}
          {@render strengthField(op.strength, about.defaults.concept.strength, -2.5, 2.5, 0.01, `relative to L${op.layer}'s median residual norm`, (v, r) => strength(op, v, r), about.fluency?.concept ?? null)}
        {:else if current.kind === "neurons"}
          {@const op = current}
          {#if op.mode !== "off"}
            {@render strengthField(op.strength, op.mode === "add" ? about.defaults.neurons.strength : op.mode === "amplify" ? 2 : 0, op.mode === "add" ? -80 : -4, op.mode === "add" ? 80 : 8, 0.1, op.mode === "add" ? "times each neuron's Δ, its difference of means" : op.mode === "amplify" ? "factor" : "value", (v, r) => strength(op, v, r), op.mode === "add" ? (about.fluency?.neurons ?? null) : null)}
          {/if}
        {:else}
          {@const op = current}
          {@render strengthField(op.alpha, about.defaults.transplant.alpha, 0, 1, 0.01, "α: 0 keeps the target, 1 takes the source", (v, r) => strength(op, v, r), null)}
        {/if}
        {#if pg.busy}<p class="busy" role="status">{pg.busy}</p>{/if}
        {#if pg.building}<Progress label="Concept build" value={pg.building.done} max={pg.building.of} unit="sentences" />{/if}
      </div>
      {/key}
    {/if}

    <div class="compare">
      {@render reply("Unedited", pg.unedited, null)}
      {@render reply(`◆ Edited${onCount === 1 ? "" : ` by ${onCount} ops`}`, pg.edited, diff)}
    </div>
    <div class="row prompt-row">
      <div class="grow"><Select label="Prompt" value={pg.prompt} options={presets} onchange={(v) => { pg.prompt = v; pg.changed(); pg.run(false); }} /></div>
      <Button onclick={() => pg.run(false)}>Run again</Button>
      <Info about="The comparison">
        <p>Same prompt and same seed, with greedy decoding, so a difference comes from the ops.</p>
        <p>While you drag, the edited side shows a 40-token preview, dimmed and labelled; the full reply follows on release.</p>
      </Info>
    </div>
    <Disclosure summary="Write my own prompt" bind:open={ownPrompt}>
      <TextField label="Your prompt" bind:value={pg.prompt} onchange={() => { pg.changed(); pg.run(false); }} />
    </Disclosure>
  </section>

  {#each live.monitors as m (m.name)}
    {@const off = promptEdited && onCount > 0}
    <p class="mon">
      {#key off}<span class="shape" class:uncal={off} aria-hidden="true" in:swap>{off ? "◇" : "○"}</span>{/key} <b>{m.name}</b>
      {#key off}<span in:swap>{#if off}is <span class="uncal">uncalibrated under intervention</span>, because an op edits prompt positions. Its actions still run.{:else}stays calibrated: these ops edit generated tokens only.{/if}</span>{/key}
    </p>
  {:else}
    <p class="meta">No monitors are on, so none read these requests.</p>
  {/each}

  <div class="folds">
    {#if about && current}
      <Disclosure tone="section" summary="Advanced" now={settings}>
        <div class="fields">
        {#if current.kind === "concept"}
          {@const op = current}
          <div class="field">
            <span class="label">Layer</span>
            <div class="inline">
              <Slider label="Layer" value={op.layer} min={0} max={about.layers - 1} step={1} defaultValue={about.defaults.concept.layer} defaultLabel="default" format={(v) => `L${v}`} oncommit={(v) => relayer(op, v)} />
              <span class="mono val">L{op.layer}</span>
            </div>
          </div>
          <div class="field">
            <span class="row strength"><span class="label">Which tokens it edits</span> <Info about="Which tokens it edits"><p>Generated only keeps the prompt cached and prompt monitors calibrated. All also edits the prompt, so prompt monitors become uncalibrated under intervention.</p></Info></span>
            <Segmented
              label="Which tokens it edits"
              value={op.scope}
              options={[
                { value: "generated", label: "Generated only" },
                { value: "all", label: "All" },
              ]}
              onchange={(v) => { op.scope = v; pg.changed(); pg.run(false); }} />
          </div>
          {#if op.norm !== undefined}<p class="quiet">L{op.layer}'s median residual norm here: <span class="mono">{op.norm.toFixed(1)}</span>, so strength <span class="mono">1</span> adds a vector that long.</p>{/if}
        {:else if current.kind === "neurons"}
          {@const op = current}
          <div class="field">
            <div class="inline">
              <NumberField label="Neurons" value={op.count} step={1} min={1} max={100} width="5ch" oncommit={(v) => { op.count = Math.max(1, Math.min(100, Math.round(v))); pg.changed(); void pg.prepare(op).then(() => pg.run(false)); }} />
              <span class="quiet">the top {op.count} for {op.concept.name}, ranked over every layer by how much more they fire on the examples than on the twins</span>
            </div>
          </div>
          <div class="field">
            <Segmented
              label="Change"
              value={op.mode}
              options={[
                { value: "add", label: "Push (+ s·Δ)" },
                { value: "amplify", label: "Amplify (×)" },
                { value: "clamp", label: "Clamp (=)" },
                { value: "off", label: "Switch off" },
              ]}
              onchange={(m) => { op.mode = m; if (m === "amplify" && op.strength > 20) op.strength = 2; pg.changed(); pg.run(false); }} />
          </div>
          <div class="field">
            <span class="label">Tokens covered</span>
            <div class="inline">
              <Slider label="Tokens covered" value={op.fraction} min={0.05} max={1} step={0.05} format={(v) => `${Math.round(v * 100)}%`} oncommit={(v) => { op.fraction = v; pg.changed(); pg.run(false); }} />
              <span class="mono val">{Math.round(op.fraction * 100)}%</span>
            </div>
            <span class="quiet">A fraction picks tokens with a fixed seed, so the same edit gives the same reply.</span>
          </div>
          {#if op.neurons.length > 0}
            <p class="quiet neurons">{#each op.neurons.slice(0, 12) as n, k (k)}<span class="mono">L{n.layer}#{n.index}</span> <span class="mono">Δ {n.delta.toFixed(2)}</span>{k < Math.min(12, op.neurons.length) - 1 ? " · " : ""}{/each}{op.neurons.length > 12 ? ` · and ${op.neurons.length - 12} more` : ""}</p>
          {/if}
        {:else}
          {@const op = current}
          <div class="field">
            <span class="label">Layer</span>
            <div class="inline">
              <Slider label="Layer" value={op.layer} min={0} max={about.layers - 1} step={1} defaultValue={about.defaults.transplant.layer} defaultLabel="default" format={(v) => `L${v}`} oncommit={(v) => relayer(op, v)} />
              <span class="mono val">L{op.layer}</span>
            </div>
          </div>
          {#if op.prepared && op.prepared.forPrompt === pg.prompt}
            {@const p = op.prepared}
            <div class="field">
              <span class="label">Alignment · automatic, from the end of the words that differ</span>
              <div class="tokens" aria-label="Source tokens">
                <span class="side">source</span>
                {#each p.source_tokens as [pos, text] (pos)}<span class="tok mono" class:span={pos >= p.source_span[0] && pos < p.source_span[1]}>{text.replace(/ /g, "·")}</span>{/each}
              </div>
              <div class="tokens" aria-label="Target tokens">
                <span class="side">target</span>
                {#each p.target_tokens as [pos, text] (pos)}<span class="tok mono" class:span={pos >= p.target_span[0] && pos < p.target_span[1]}>{text.replace(/ /g, "·")}</span>{/each}
              </div>
              <p class="quiet">
                {#each p.links as [s, t], k (k)}<span class="mono">{(p.source_tokens.find((x) => x[0] === s)?.[1] ?? "").trim()}</span> → <span class="mono">{(p.target_tokens.find((x) => x[0] === t)?.[1] ?? "").trim()}</span>{k < p.links.length - 1 ? ", " : ""}{/each}
                at <span class="mono">L{p.layer}</span>.
              </p>
            </div>
          {:else}
            <p class="quiet">{pg.busy ?? "The alignment appears once the source is read."}</p>
          {/if}
        {/if}
        </div>
      </Disclosure>
    {/if}
    <Disclosure tone="section" summary="Ops" now="{onCount} on, applied top to bottom">
      <div class="ops">
      <ol class="list">
        {#each pg.ops as op, i (op.id)}
          <li class:sel={pg.selected === op.id} class:off={!op.on} animate:glide in:grow out:leave>
            <button class="pick" onclick={() => (pg.selected = op.id)} onkeydown={(e) => keymove(e, op)} aria-current={pg.selected === op.id}>
              <span class="num-badge mono" aria-hidden="true">{i + 1}</span>
              <span class="what"><span class="name"><b>{NAMES[op.kind]}</b>{op.kind !== "transplant" ? ` · ${op.concept.name}` : ""}</span><span class="meta mono">{#each describe(op).split(" · ") as part, j (j)}{#if j > 0}{" "}{/if}<span class="part">{j > 0 ? "· " : ""}{part}</span>{/each}</span></span>
            </button>
            <span class="tools">
              <Button variant="quiet" size="sm" icon aria-label="Move {NAMES[op.kind]} up" disabled={i === 0} onclick={() => pg.move(op.id, -1)}>↑</Button>
              <Button variant="quiet" size="sm" icon aria-label="Move {NAMES[op.kind]} down" disabled={i === pg.ops.length - 1} onclick={() => pg.move(op.id, 1)}>↓</Button>
              <Toggle on={op.on} label="{NAMES[op.kind]} on" hideLabel stateWords={false} onchange={() => retoggle(op)} />
              <Button variant="quiet" size="sm" icon aria-label="Remove {NAMES[op.kind]}" onclick={() => pg.remove(op.id)}>✕</Button>
            </span>
          </li>
        {/each}
      </ol>
      {#if pg.ops.length === 0}<EmptyState compact title="No ops yet.">Add one below: the reply is compared with the unedited one.</EmptyState>{/if}
      <p class="label">Add an op</p>
      <div class="adds">
        <Button size="sm" onclick={() => pg.add("concept")}>+ Concept</Button>
        <Button size="sm" onclick={() => pg.add("neurons")}>+ Neurons</Button>
        <Button size="sm" onclick={() => pg.add("transplant")}>+ Transplant</Button>
      </div>
      <p class="quiet">Order changes the result. Reorder with the arrows, or <kbd>Alt</kbd> + <kbd>↑</kbd> <kbd>↓</kbd> on a selected op. Rotate, blend, knock out and steer arrive later.</p>
      </div>
    </Disclosure>
    <Disclosure tone="section" summary="Name, load and export" now={pg.name}>
      <div class="row">
        <TextField label="Behaviour name" bind:value={pg.name} onchange={() => pg.changed()} />
        <FileButton label="Load" accept=".safetensors" onfile={(f) => void pg.open(f)} />
        <Button onclick={exportFile}>Export file</Button>
        {#if pg.savedSha && !pg.dirty}<span class="meta">saved as <span class="mono">{pg.savedSha.slice(0, 12)}</span></span>{/if}
      </div>
    </Disclosure>
  </div>
</div>

{#snippet strengthField(value: number, fallback: number, min: number, max: number, step: number, what: string, set: (v: number, release: boolean) => void, zones: Zones | null)}
  <div class="field">
    <span class="row strength"><span class="label">Strength</span>
      <Info about="Strength">
        <p>Strength is {what}. The model's default is {fallback}. Any value works, past either end of the slider too.</p>
        {#if zones}
          <p><span class="zone-key" aria-hidden="true"></span> Low-fluency zone: from {zones.low.from} down and {zones.high.from} up, a judge model found fewer than half the outputs fluent. It found at least half fluent at {zones.low.fluent_to} and {zones.high.fluent_to}; the edge lies in the lighter band between. Text there may still be readable, and the effect still real.</p>
        {:else}
          <p>The low-fluency zone isn't measured for this model or op, so nothing is shaded.</p>
        {/if}
      </Info>
      {#if zones}<span class="meta"><span class="zone-key" aria-hidden="true"></span> less fluent here</span>{/if}
    </span>
    <div class="inline">
      <Slider label="Strength" {value} {min} {max} {step} defaultValue={fallback} zones={bands(zones, min, max)} oninput={(v) => set(v, false)} oncommit={(v) => set(v, true)} />
      <NumberField label="Strength value" hideLabel {value} {step} {min} {max} oncommit={(v) => set(v, true)} />
      <Button size="sm" variant="quiet" onclick={() => set(fallback, true)}>Reset to default</Button>
    </div>
  </div>
{/snippet}

{#snippet reply(title: string, r: typeof pg.unedited, at: number | null)}
  <div class="side-card" class:dim={r.preview && r.state !== "failed"} class:edited-side={title.startsWith("◆")} aria-busy={r.state === "waiting" || r.state === "streaming"}>
    <div class="row">
      <span class="label grow" class:edited={title.startsWith("◆")}>{title}</span>
      {#if r.preview}<span class="meta">preview</span>{/if}
      {#if r.state === "done" && r.monitors.length > 0}
        {@const fired = r.monitors.find((m) => m.action !== null)}
        <span class="fade-in"><BadgeChip badge={fired ? (fired.blocked ? "blocked" : "flagged") : "none"} reply /></span>
      {/if}
    </div>
    {#if r.state === "failed"}
      <p class="problem" in:fromControl>{r.error}</p>
    {:else if r.error}
      <p class="quiet">{r.error}</p>
    {:else if r.state === "waiting"}
      <p class="quiet">Generating…</p>
    {:else}
      {#if at !== null && at < r.text.length}
        {@const [b, e] = wordAt(r.text, at)}
        <div class="said"><Markdown text={r.text} starts={[0, b, e]}>{#snippet piece(i, t)}{#if i === 1}<mark class="diff" title="first difference from the unedited reply">{t}</mark>{:else}{t}{/if}{/snippet}</Markdown></div>
      {:else}
        <div class="said"><Markdown text={r.text} /></div>
      {/if}
      <p class="meta">
        {r.state === "streaming" ? "streaming" : r.preview ? "preview" : "full reply"} · <span class="mono">{r.tokens} tokens</span>{#if at !== null && title.startsWith("◆")}{" · first difference marked"}{/if}{#if r.edited}{" · behaviour "}<span class="mono" title="the behaviour's SHA-256, first 12 digits">{String(r.edited.behaviour_sha256 ?? "").slice(0, 12)}</span>{/if}
      </p>
    {/if}
  </div>
{/snippet}

<style>
  .playground {
    gap: 24px;
    max-width: 1180px;
    width: 100%;
    margin-inline: auto;
  }
  .top,
  .files {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .lead {
    gap: 20px;
    padding: 22px 24px;
  }
  .strength {
    gap: 4px;
  }
  .strength .meta {
    margin-left: auto;
  }
  .ops {
    display: grid;
    gap: 12px;
    max-width: 620px;
  }
  .mon {
    margin: 0;
    color: var(--ink-2);
  }
  .folds {
    border-bottom: 1px solid var(--line);
  }
  .dot {
    color: var(--blue);
  }
  .label {
    margin: 0;
  }
  .busy {
    margin: 0;
    font-size: var(--t-meta);
    color: var(--teal);
  }
  .list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .list li {
    display: flex;
    align-items: center;
    gap: 4px;
    border: 1px solid var(--line);
    border-radius: var(--radius-control);
    background: var(--bg);
    padding-right: 4px;
    transition: border-color var(--quick) var(--ease-out), background-color var(--quick) var(--ease-out);
  }
  .list li.sel {
    border-color: var(--accent);
    background: var(--phthalo);
  }
  .list li.off .what {
    opacity: 0.55;
  }
  .pick {
    flex: 1;
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
    padding: 8px 10px;
    background: none;
    border: none;
    color: var(--ink);
    font: inherit;
    text-align: left;
    cursor: pointer;
    border-radius: var(--radius-control);
  }
  .num-badge {
    flex: none;
    width: 20px;
    height: 20px;
    display: grid;
    place-items: center;
    border-radius: 50%;
    font-size: 11px;
    color: var(--blue);
    border: 1px solid color-mix(in srgb, var(--blue) 50%, transparent);
  }
  .what {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }
  .what .name,
  .what .part {
    white-space: nowrap;
  }
  .what .name {
    font-size: var(--t-ui);
  }
  .what .meta {
    display: flex;
    flex-wrap: wrap;
    column-gap: 4px;
    font-size: 11.5px;
  }
  .tools {
    display: flex;
    align-items: center;
    gap: 2px;
  }
  .adds {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .fields {
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .inline {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    flex-wrap: wrap;
  }
  .val {
    padding-top: 5px;
    min-width: 4ch;
  }
  .zone-key {
    display: inline-block;
    width: 18px;
    height: 10px;
    vertical-align: -1px;
    background: repeating-linear-gradient(135deg, color-mix(in srgb, var(--flagged) 55%, transparent) 0 2px, transparent 2px 6px);
    border: 1px solid color-mix(in srgb, var(--flagged) 45%, transparent);
  }
  .define {
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding: 14px;
    border: 1px dashed var(--line-strong);
    border-radius: var(--radius-control);
  }
  .neurons {
    word-spacing: 1px;
  }
  .tokens {
    display: flex;
    flex-wrap: wrap;
    gap: 3px;
    align-items: center;
  }
  .side {
    font-size: var(--t-label);
    color: var(--ink-2);
    width: 52px;
  }
  .tok {
    font-size: 12px;
    padding: 1px 4px;
    border-radius: 3px;
    background: var(--raised);
  }
  .tok.span {
    background: color-mix(in srgb, var(--blue) 22%, transparent);
    box-shadow: inset 0 -2px 0 var(--blue);
  }
  .uncal {
    color: var(--blue);
  }
  .prompt-row {
    align-items: flex-end;
  }
  .compare {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 28px;
  }
  .side-card {
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding: 2px 0 2px 16px;
    border-left: 2px solid var(--line);
    min-width: 0;
  }
  .side-card.edited-side {
    border-left-color: var(--blue);
  }
  .side-card.dim .said {
    color: var(--ink-3);
  }
  .edited {
    color: var(--blue);
  }
  .said {
    transition: color var(--quick) var(--ease-out);
  }
  .diff {
    color: inherit;
    background: color-mix(in srgb, var(--blue) 22%, transparent);
    box-shadow: inset 0 -2px 0 var(--blue);
    border-radius: 2px;
  }
  @media (max-width: 900px) {
    .compare {
      grid-template-columns: minmax(0, 1fr);
    }
  }
</style>
