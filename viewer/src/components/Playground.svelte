<script lang="ts">
  import { onMount } from "svelte";
  import { live, playground as pg } from "../lib/app.svelte";
  import type { Zones } from "../lib/playground.svelte";
  import { describe, editsPrompt, firstDifference, OCEAN, PROMPTS, wordAt, type Op } from "../lib/ops";
  import BadgeChip from "./BadgeChip.svelte";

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

  let fileInput = $state<HTMLInputElement | null>(null);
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
  function opened(e: Event): void {
    const f = (e.currentTarget as HTMLInputElement).files?.[0];
    if (f) void pg.open(f);
  }
</script>

<div class="page">
  {#if pg.problem}
    <p class="problem" role="alert">{pg.problem}</p>
  {/if}

  <section class="card bar" aria-label="Behaviour">
    <label class="label" for="bname">Behaviour</label>
    <input id="bname" class="name" bind:value={pg.name} oninput={() => pg.changed()} />
    {#if pg.dirty}<span class="meta"><span class="dot" aria-hidden="true">●</span> unsaved changes</span>{:else if pg.savedSha}<span class="meta">saved as <span class="mono">{pg.savedSha.slice(0, 12)}</span></span>{/if}
    <span class="grow"></span>
    <button class="btn" onclick={save}>Save</button>
    <button class="btn" onclick={() => fileInput?.click()}>Load</button>
    <input bind:this={fileInput} type="file" accept=".safetensors" hidden onchange={opened} />
    <button class="btn" onclick={exportFile}>Export file</button>
    {#if exportUrl}<span class="sr" role="status">Saved.</span>{/if}
  </section>

  <div class="work">
    <section class="card ops" aria-label="Ops">
      <div class="row"><p class="label grow">Ops · applied top to bottom</p><span class="meta"><span class="mono">{onCount}</span> on</span></div>
      <ol class="list">
        {#each pg.ops as op, i (op.id)}
          <li class:sel={pg.selected === op.id} class:off={!op.on}>
            <button class="pick" onclick={() => (pg.selected = op.id)} onkeydown={(e) => keymove(e, op)} aria-current={pg.selected === op.id}>
              <span class="grip" aria-hidden="true">⋮⋮</span>
              <span class="what"><span class="name"><b>{NAMES[op.kind]}</b>{op.kind !== "transplant" ? ` · ${op.concept.name}` : ""}</span><span class="meta mono">{#each describe(op).split(" · ") as part, j (j)}{#if j > 0}{" "}{/if}<span class="part">{j > 0 ? "· " : ""}{part}</span>{/each}</span></span>
            </button>
            <span class="tools">
              <button class="icon" aria-label="Move {NAMES[op.kind]} up" disabled={i === 0} onclick={() => pg.move(op.id, -1)}>↑</button>
              <button class="icon" aria-label="Move {NAMES[op.kind]} down" disabled={i === pg.ops.length - 1} onclick={() => pg.move(op.id, 1)}>↓</button>
              <label class="switch"><input type="checkbox" checked={op.on} onchange={() => retoggle(op)} /><span class="sr">{NAMES[op.kind]} on</span></label>
              <button class="icon" aria-label="Remove {NAMES[op.kind]}" onclick={() => pg.remove(op.id)}>×</button>
            </span>
          </li>
        {/each}
      </ol>
      <p class="label">Add an op</p>
      <div class="adds">
        <button class="btn" onclick={() => pg.add("concept")}>+ Concept</button>
        <button class="btn" onclick={() => pg.add("neurons")}>+ Neurons</button>
        <button class="btn" onclick={() => pg.add("transplant")}>+ Transplant</button>
      </div>
      <p class="quiet">Select an op and press Alt + ↑ ↓ to reorder. Order changes the result. Rotate, blend, knock out and steer arrive later.</p>
    </section>

    <section class="card editor" aria-label="Op settings">
      {#if !about}
        <p class="quiet">{pg.problem ? "" : "Reading the engine's ops…"}</p>
      {:else if !current}
        <p class="quiet">No op selected. Add one on the left.</p>
      {:else}
        <div class="row">
          <p class="label grow">{current.kind === "concept" ? "Concept slider" : current.kind === "neurons" ? "Neurons" : "Thought transplant"} · op <span class="mono">{pg.ops.indexOf(current) + 1}</span> of <span class="mono">{pg.ops.length}</span></p>
          <span class="meta">
            works from: {about.smallest_size[current.kind] ?? "not yet measured"}{#if smallerThan(about.base_model, about.smallest_size[current.kind])}; this is {about.base_model}, so it may do little{/if}
          </span>
        </div>

        {#if current.kind !== "transplant"}
          {@const op = current}
          <div class="field">
            <span class="label">Concept</span>
            <div class="seg">
              <button class:on={op.concept.name === OCEAN.name && !defining} onclick={() => { defining = false; if (op.concept !== OCEAN) { op.concept = OCEAN; if (op.kind === "concept") { op.direction = undefined; } else { op.neurons = []; } void pg.prepare(op).then(() => pg.run(false)); } }}>ocean</button>
              {#if op.concept.name !== OCEAN.name}<button class="on">{op.concept.name}</button>{/if}
              <button class:on={defining} onclick={() => (defining = !defining)}>Define new…</button>
            </div>
            <span class="quiet">From <span class="mono">{op.concept.examples.length}</span> example sentences against <span class="mono">{op.concept.twins.length}</span> twins without the concept.</span>
          </div>
          {#if defining}
            <div class="define">
              <label>Name <input bind:value={newName} placeholder="e.g. formal" /></label>
              <label>Examples, one per line<textarea bind:value={newExamples} rows="4" placeholder="Sentences that show the concept"></textarea></label>
              <label>Twins, one per line<textarea bind:value={newTwins} rows="4" placeholder="The same sentences, without it"></textarea></label>
              <button class="btn primary" onclick={() => define(op)}>Compute the direction</button>
            </div>
          {/if}
        {/if}

        {#if current.kind === "concept"}
          {@const op = current}
          <div class="field">
            <label class="label" for="layer">Layer</label>
            <div class="inline">
              <input id="layer" type="range" min="0" max={about.layers - 1} step="1" value={op.layer} onchange={(e) => relayer(op, Number(e.currentTarget.value))} />
              <span class="mono">L{op.layer}</span><span class="quiet">of <span class="mono">L0</span> to <span class="mono">L{about.layers - 1}</span>; default <span class="mono">L{about.defaults.concept.layer}</span>, the middle</span>
            </div>
          </div>
          <div class="field">
            <span class="label">Positions</span>
            <div class="seg">
              <button class:on={op.scope === "generated"} onclick={() => { op.scope = "generated"; pg.changed(); pg.run(false); }}>Generated only</button>
              <button class:on={op.scope === "all"} onclick={() => { op.scope = "all"; pg.changed(); pg.run(false); }}>All</button>
            </div>
            <span class="quiet">Generated only keeps the prompt cached and prompt monitors calibrated.</span>
          </div>
          {@render strengthField(op.strength, about.defaults.concept.strength, -2.5, 2.5, 0.01, `relative to L${op.layer}'s median residual norm`, (v, r) => strength(op, v, r), about.fluency?.concept ?? null)}
          {#if op.norm !== undefined}<p class="quiet">L{op.layer}'s median residual norm here: <span class="mono">{op.norm.toFixed(1)}</span>, so strength <span class="mono">1</span> adds a vector that long.</p>{/if}
        {:else if current.kind === "neurons"}
          {@const op = current}
          <div class="field">
            <label class="label" for="count">Neurons</label>
            <div class="inline">
              <span class="quiet">the top</span>
              <input id="count" class="num" type="number" min="1" max="100" step="1" value={op.count} onchange={(e) => { op.count = Math.max(1, Math.min(100, Math.round(Number(e.currentTarget.value)))); pg.changed(); void pg.prepare(op).then(() => pg.run(false)); }} />
              <span class="quiet">for {op.concept.name}, ranked over every layer by how much more they fire on the examples than on the twins</span>
            </div>
          </div>
          <div class="field">
            <span class="label">Change</span>
            <div class="seg">
              {#each [["add", "Push (+ s·Δ)"], ["amplify", "Amplify (×)"], ["clamp", "Clamp (=)"], ["off", "Switch off"]] as [m, name] (m)}
                <button class:on={op.mode === m} onclick={() => { op.mode = m as typeof op.mode; if (m === "amplify" && op.strength > 20) op.strength = 2; pg.changed(); pg.run(false); }}>{name}</button>
              {/each}
            </div>
          </div>
          {#if op.mode !== "off"}
            {@render strengthField(op.strength, op.mode === "add" ? about.defaults.neurons.strength : op.mode === "amplify" ? 2 : 0, op.mode === "add" ? -80 : -4, op.mode === "add" ? 80 : 8, 0.1, op.mode === "add" ? "times each neuron's Δ, its difference of means" : op.mode === "amplify" ? "factor" : "value", (v, r) => strength(op, v, r), op.mode === "add" ? (about.fluency?.neurons ?? null) : null)}
          {/if}
          <div class="field">
            <label class="label" for="frac">Tokens covered</label>
            <div class="inline">
              <input id="frac" type="range" min="0.05" max="1" step="0.05" value={op.fraction} onchange={(e) => { op.fraction = Number(e.currentTarget.value); pg.changed(); pg.run(false); }} />
              <span class="mono">{Math.round(op.fraction * 100)}%</span>
            </div>
            <span class="quiet">A fraction picks tokens with a fixed seed, so the same edit gives the same reply.</span>
          </div>
          {#if op.neurons.length > 0}
            <p class="quiet neurons">{#each op.neurons.slice(0, 12) as n, k (k)}<span class="mono">L{n.layer}#{n.index}</span> <span class="mono">Δ {n.delta.toFixed(2)}</span>{k < Math.min(12, op.neurons.length) - 1 ? " · " : ""}{/each}{op.neurons.length > 12 ? ` · and ${op.neurons.length - 12} more` : ""}</p>
          {/if}
        {:else}
          {@const op = current}
          <div class="field">
            <label class="label" for="src">Source prompt</label>
            <input id="src" class="text" bind:value={op.source} onchange={() => { op.prepared = undefined; pg.changed(); pg.run(false); }} />
            <span class="quiet">Its thoughts at the layer are blended into the target, the prompt below. This edits prompt positions.</span>
          </div>
          <div class="field">
            <label class="label" for="tlayer">Layer</label>
            <div class="inline">
              <input id="tlayer" type="range" min="0" max={about.layers - 1} step="1" value={op.layer} onchange={(e) => relayer(op, Number(e.currentTarget.value))} />
              <span class="mono">L{op.layer}</span><span class="quiet">default <span class="mono">L{about.defaults.transplant.layer}</span>, a tenth of the depth</span>
            </div>
          </div>
          {@render strengthField(op.alpha, about.defaults.transplant.alpha, 0, 1, 0.01, "α: 0 keeps the target, 1 takes the source", (v, r) => strength(op, v, r), null)}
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
        {#if pg.busy}<p class="busy" role="status">{pg.busy}</p>{/if}
        {#if pg.building}<progress class="build" max={pg.building.of} value={pg.building.done} aria-label="Concept build progress"></progress>{/if}
      {/if}
    </section>
  </div>

  <section class="card" aria-label="Monitors under these ops">
    <p class="label">Monitors under these ops</p>
    {#each live.monitors as m (m.name)}
      <p class="mon">
        {#if promptEdited && onCount > 0}
          <span class="shape uncal" aria-hidden="true">◇</span> <b>{m.name}</b> · prompt monitor · <span class="uncal">uncalibrated under intervention</span>, because an op edits prompt positions · its actions still run
        {:else}
          <span class="shape" aria-hidden="true">○</span> <b>{m.name}</b> · prompt monitor · calibrated, because the ops edit generated tokens only
        {/if}
      </p>
    {:else}
      <p class="quiet">No monitors are on.</p>
    {/each}
  </section>

  <section class="card" aria-label="Compare">
    <div class="row">
      <label class="label" for="prompt">Same prompt, same seed</label>
      <input id="prompt" class="text grow" bind:value={pg.prompt} onchange={() => { pg.changed(); pg.run(false); }} list="prompts" />
      <datalist id="prompts">{#each PROMPTS as p (p)}<option value={p}></option>{/each}</datalist>
      <button class="btn" onclick={() => pg.run(false)}>Run again</button>
    </div>
    <div class="compare">
      {@render reply("Unedited", pg.unedited, null)}
      {@render reply(`◆ Edited · ${onCount} op${onCount === 1 ? "" : "s"}`, pg.edited, diff)}
    </div>
    <p class="quiet">
      Greedy decoding, so a difference comes from the ops. While you drag, the edited side shows a <span class="mono">40</span>-token preview, dimmed and labelled; the full reply follows on release.
      {#if !measuredHere && about}Defaults were measured on {about.defaults.measured_on}, not on {about.base_model}.{/if}
    </p>
  </section>
</div>

{#snippet strengthField(value: number, fallback: number, min: number, max: number, step: number, what: string, set: (v: number, release: boolean) => void, zones: Zones | null)}
  <div class="field">
    <span class="label">Strength · {what}</span>
    <div class="inline">
      <div class="slider">
        <input type="range" {min} {max} {step} value={Math.max(min, Math.min(max, value))} aria-label="Strength" oninput={(e) => set(Number(e.currentTarget.value), false)} onchange={(e) => set(Number(e.currentTarget.value), true)} />
        {#if zones}
          {@const at = (v: number) => Math.max(0, Math.min(100, ((v - min) / (max - min)) * 100))}
          <span class="zone" style="left: 0; width: {at(zones.low.from)}%" title="low fluency: fewer than half the judged outputs were fluent"></span>
          <span class="zone edge" style="left: {at(zones.low.from)}%; width: {at(zones.low.fluent_to) - at(zones.low.from)}%" title="the low-fluency edge lies somewhere in here"></span>
          <span class="zone edge" style="left: {at(zones.high.fluent_to)}%; width: {at(zones.high.from) - at(zones.high.fluent_to)}%" title="the low-fluency edge lies somewhere in here"></span>
          <span class="zone" style="left: {at(zones.high.from)}%; width: {100 - at(zones.high.from)}%" title="low fluency: fewer than half the judged outputs were fluent"></span>
        {/if}
        <span class="default" style="left: {((fallback - min) / (max - min)) * 100}%" title="model default"></span>
      </div>
      <input class="num" type="number" {step} {value} aria-label="Strength value" onchange={(e) => set(Number(e.currentTarget.value), true)} />
      <button class="btn small" onclick={() => set(fallback, true)}>Reset to default</button>
    </div>
    <span class="quiet">
      Model default <span class="mono">{fallback}</span>. Any value works, past either end of the slider too.
      {#if zones}
        Shaded: low fluency, from <span class="mono">{zones.low.from}</span> down and <span class="mono">{zones.high.from}</span> up, where a judge model found fewer than half the outputs fluent. It found at least half fluent at <span class="mono">{zones.low.fluent_to}</span> and <span class="mono">{zones.high.fluent_to}</span>; the edge lies in the lighter band between. Text there may still be readable, and the effect still real.
      {:else}
        The low-fluency zone isn't measured for this model or op, so nothing is shaded.
      {/if}
    </span>
  </div>
{/snippet}

{#snippet reply(title: string, r: typeof pg.unedited, at: number | null)}
  <div class="side-card" class:dim={r.preview && r.state !== "failed"} aria-busy={r.state === "waiting" || r.state === "streaming"}>
    <div class="row">
      <span class="label grow" class:edited={title.startsWith("◆")}>{title}</span>
      {#if r.preview}<span class="meta">preview</span>{/if}
      {#if r.state === "done" && r.monitors.length > 0}
        {@const fired = r.monitors.find((m) => m.action !== null)}
        <BadgeChip badge={fired ? (fired.blocked ? "blocked" : "flagged") : "none"} reply />
      {/if}
    </div>
    {#if r.state === "failed"}
      <p class="problem">{r.error}</p>
    {:else if r.error}
      <p class="quiet">{r.error}</p>
    {:else if r.state === "waiting"}
      <p class="quiet">Generating…</p>
    {:else}
      {#if at !== null && at < r.text.length}
        {@const [b, e] = wordAt(r.text, at)}
        <p class="said">{r.text.slice(0, b)}<mark class="diff" title="first difference from the unedited reply">{r.text.slice(b, e)}</mark>{r.text.slice(e)}</p>
      {:else}
        <p class="said">{r.text}</p>
      {/if}
      <p class="meta">
        {r.state === "streaming" ? "streaming" : r.preview ? "preview" : "full reply"} · <span class="mono">{r.tokens} tokens</span>{#if at !== null && title.startsWith("◆")}{" · first difference marked"}{/if}{#if r.edited}{" · behaviour "}<span class="mono" title="the behaviour's SHA-256, first 12 digits">{String(r.edited.behaviour_sha256 ?? "").slice(0, 12)}</span>{/if}
      </p>
    {/if}
  </div>
{/snippet}

<style>
  .page {
    max-width: 1328px;
    margin: 0 auto;
    padding: 24px 28px 40px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-panel);
    padding: 16px 20px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-width: 0;
  }
  .bar {
    flex-direction: row;
    align-items: center;
    flex-wrap: wrap;
  }
  .name {
    font: inherit;
    font-size: 15px;
    font-weight: 600;
    background: transparent;
    border: 1px solid transparent;
    border-radius: var(--radius-control);
    color: var(--ink);
    padding: 4px 6px;
    min-width: 0;
  }
  .name:hover,
  .name:focus {
    border-color: var(--line-strong);
  }
  .dot {
    color: var(--flagged);
  }
  .work {
    display: grid;
    grid-template-columns: minmax(260px, 340px) minmax(0, 1fr);
    gap: 18px;
  }
  .row {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .grow {
    flex: 1 0 auto;
  }
  /* A text field takes its own line when a row is too narrow to show a prompt beside its label. */
  .text.grow {
    flex: 1 1 18rem;
    min-width: 0;
  }
  .label {
    margin: 0;
  }
  .meta {
    font-size: 12px;
    color: var(--ink-2);
  }
  .quiet {
    margin: 0;
    font-size: 12px;
    color: var(--ink-2);
    line-height: 1.5;
  }
  .problem {
    margin: 0;
    padding: 10px 14px;
    border: 1px solid var(--blocked);
    border-radius: var(--radius-control);
    color: var(--ink);
    font-size: 13px;
  }
  .build {
    width: 100%;
    height: 6px;
    accent-color: var(--accent);
  }
  .busy {
    margin: 0;
    font-size: 12px;
    color: var(--teal);
  }
  .btn {
    font: inherit;
    font-size: 13px;
    height: 32px;
    padding: 0 12px;
    border-radius: var(--radius-control);
    border: 1px solid var(--line-strong);
    background: transparent;
    color: var(--ink);
    cursor: pointer;
    white-space: nowrap;
  }
  .btn.primary {
    background: var(--accent-fill);
    border-color: var(--accent-fill);
    color: var(--on-accent-fill);
  }
  .btn.small {
    height: 28px;
    font-size: 12px;
  }
  .list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .list li {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    border: 1px solid var(--line);
    border-radius: var(--radius-control);
    padding: 6px 8px;
  }
  .list li.sel {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 8%, transparent);
  }
  .list li.off .what {
    color: var(--ink-2);
  }
  .pick {
    all: unset;
    display: flex;
    gap: 8px;
    align-items: center;
    flex: 1 1 150px;
    min-width: 0;
    cursor: pointer;
    font-size: 13px;
  }
  .pick:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .grip {
    color: var(--ink-3);
    font-size: 12px;
  }
  .what {
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .what .name,
  .what .part {
    white-space: nowrap;
  }
  .what .name {
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .tools {
    display: flex;
    align-items: center;
    gap: 2px;
    flex: none;
    margin-left: auto;
  }
  .icon {
    width: 28px;
    height: 28px;
    border: none;
    background: transparent;
    color: var(--ink-2);
    border-radius: var(--radius-control);
    cursor: pointer;
    font: inherit;
  }
  .icon:hover:not(:disabled) {
    color: var(--ink);
    background: var(--raised);
  }
  .icon:disabled {
    opacity: 0.35;
    cursor: default;
  }
  .switch {
    display: inline-flex;
    align-items: center;
    padding: 0 4px;
  }
  .switch input {
    accent-color: var(--accent);
    width: 16px;
    height: 16px;
  }
  .sr {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
  }
  .adds {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .inline {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .seg {
    display: inline-flex;
    flex-wrap: wrap;
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-control);
    padding: 2px;
    gap: 2px;
    align-self: flex-start;
  }
  .seg button {
    font: inherit;
    font-size: 13px;
    min-height: 28px;
    padding: 0 10px;
    border: none;
    border-radius: 4px;
    background: transparent;
    color: var(--ink-2);
    cursor: pointer;
  }
  .seg button.on {
    background: var(--phthalo);
    color: var(--ink);
  }
  input[type="range"] {
    accent-color: var(--accent);
    width: 100%;
  }
  .slider {
    position: relative;
    flex: 1 1 240px;
    min-width: 180px;
    display: flex;
    align-items: center;
  }
  .zone {
    position: absolute;
    top: calc(50% - 3px);
    height: 6px;
    background: color-mix(in srgb, var(--flagged) 45%, transparent);
    pointer-events: none;
  }
  .zone.edge {
    background: color-mix(in srgb, var(--flagged) 18%, transparent);
  }
  .default {
    position: absolute;
    top: -6px;
    width: 2px;
    height: 8px;
    background: var(--ink);
    transform: translateX(-1px);
    pointer-events: none;
  }
  .num,
  .text,
  .define input,
  .define textarea {
    font: inherit;
    font-size: 13px;
    background: var(--bg);
    color: var(--ink);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-control);
    padding: 5px 8px;
  }
  .num {
    width: 84px;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
  }
  .text {
    min-width: 0;
  }
  .define {
    display: grid;
    gap: 10px;
    font-size: 12px;
    color: var(--ink-2);
  }
  .define label {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .define .btn {
    justify-self: start;
  }
  .neurons {
    font-size: 12px;
  }
  .tokens {
    display: flex;
    flex-wrap: wrap;
    gap: 3px;
    align-items: center;
  }
  .side {
    width: 56px;
    font-size: 11px;
    color: var(--ink-2);
  }
  .tok {
    font-size: 12px;
    padding: 1px 4px;
    border-radius: 3px;
    background: var(--raised);
    color: var(--ink-2);
  }
  .tok.span {
    color: var(--ink);
    background: color-mix(in srgb, var(--accent) 24%, transparent);
    outline: 1px solid var(--accent);
  }
  .mon {
    margin: 0;
    font-size: 13px;
  }
  .uncal {
    color: var(--blue);
  }
  .compare {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }
  .side-card {
    border: 1px solid var(--line);
    border-radius: var(--radius-control);
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
  }
  .side-card.dim .said {
    opacity: 0.6;
  }
  .edited {
    color: var(--teal);
  }
  .said {
    margin: 0;
    font-size: 15px;
    line-height: 1.6;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
  .diff {
    background: color-mix(in srgb, var(--blue) 30%, transparent);
    color: inherit;
    font-weight: 600;
    border-radius: 3px;
    padding: 1px 4px;
    box-shadow: inset 0 -3px 0 var(--blue);
  }
  @media (max-width: 900px) {
    .work,
    .compare {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  @media (max-width: 720px) {
    .page {
      padding: 16px 14px 88px;
      gap: 14px;
    }
  }
</style>
