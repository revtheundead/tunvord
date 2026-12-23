<script lang="ts">
  import BadgeChip from "../components/BadgeChip.svelte";
  import Markdown from "../components/Markdown.svelte";
  import Button from "../components/ui/Button.svelte";
  import Checkbox from "../components/ui/Checkbox.svelte";
  import Chip from "../components/ui/Chip.svelte";
  import Dialog from "../components/ui/Dialog.svelte";
  import Disclosure from "../components/ui/Disclosure.svelte";
  import EmptyState from "../components/ui/EmptyState.svelte";
  import FileButton from "../components/ui/FileButton.svelte";
  import Info from "../components/ui/Info.svelte";
  import NumberField from "../components/ui/NumberField.svelte";
  import Progress from "../components/ui/Progress.svelte";
  import RadioGroup from "../components/ui/RadioGroup.svelte";
  import Segmented from "../components/ui/Segmented.svelte";
  import Select from "../components/ui/Select.svelte";
  import Skeleton from "../components/ui/Skeleton.svelte";
  import Slider from "../components/ui/Slider.svelte";
  import TableScroll from "../components/ui/TableScroll.svelte";
  import Tabs from "../components/ui/Tabs.svelte";
  import TextField from "../components/ui/TextField.svelte";
  import Toggle from "../components/ui/Toggle.svelte";
  import Tooltip from "../components/ui/Tooltip.svelte";

  let { theme }: { theme: string } = $props();

  let a = $state(true);
  let b = $state(false);
  let on = $state(true);
  let off = $state(false);
  let radio = $state<"generated" | "all" | "prompt">("generated");
  let seg = $state<"push" | "amplify" | "clamp" | "off">("push");
  let segSm = $state<"table" | "chart">("chart");
  let sel = $state<"prompt-attack" | "jailbreak" | "pii">("prompt-attack");
  let strength = $state(0.6);
  let over = $state(3.2);
  let plain = $state(14);
  let count = $state(12);
  let far = $state(140);
  let text = $state("Calm sea");
  let bad = $state("");
  let long = $state("Waves crashed against the shore.\nThe tide came in.");
  let tab = $state<"overview" | "alarms" | "provenance">("alarms");
  let dialog = $state(false);
  let disclosure = $state(true);
  let fileName = $state("");
  const zones = [
    { from: -2.5, to: -1.6, kind: "low" as const },
    { from: -1.6, to: -1.1, kind: "edge" as const },
    { from: 1.2, to: 1.7, kind: "edge" as const },
    { from: 1.7, to: 2.5, kind: "low" as const },
  ];
  const reply = `## Two ways to say it

The tide **rises** twice a day, *roughly* every 12 hours and 25 minutes.

- Spring tides: the sun and moon line up
- Neap tides: they pull at right angles
  - smaller range

1. Check the chart
2. Use \`tide --port Bergen\`

\`\`\`sh
tunvord serve --model qwen3-1_7b-q8_0
\`\`\`

> Raw HTML stays text: <b>not bold</b>, and [this link](javascript:alert(1)) has no target.

| Port | High water |
|---|--:|
| Bergen | 06:41 |
| Oslo | 07:12 |`;
</script>

<div class="sheet">
  <p class="theme label">{theme} theme</p>

  <section>
    <h2>Type</h2>
    <p class="t-hero">Screen title, 26 / 28 px</p>
    <p class="t-title">Section heading, 20 / 22 px</p>
    <p class="t-read">Reading text, 15 / 16 px: replies and transcripts, where people read for a while.</p>
    <p class="t-ui">Interface text, 13.5 / 14 px: controls, table cells, panels.</p>
    <p class="quiet">Quiet text, 12.5 / 13 px, ink-2: explanations under a control.</p>
    <p class="label">Label, 11.5 / 12 px caps</p>
    <p><span class="mono">11.5 tok/s</span> · <span class="mono">20:31:49</span> · <span class="mono">qwen3-1_7b-q8_0</span> numbers in tabular mono</p>
    <p class="select-me">Select this sentence to see the selection colour, tinted from the palette.</p>
  </section>

  <section>
    <h2>Buttons</h2>
    <div class="grid">
      <span class="k">variants</span>
      <div class="row">
        <Button variant="primary">Primary</Button>
        <Button>Secondary</Button>
        <Button variant="quiet">Quiet</Button>
        <Button variant="danger">Danger</Button>
      </div>
      <span class="k">small</span>
      <div class="row">
        <Button variant="primary" size="sm">Primary</Button>
        <Button size="sm">Secondary</Button>
        <Button variant="quiet" size="sm">Quiet</Button>
        <Button variant="danger" size="sm">Danger</Button>
      </div>
      <span class="k">pressed · icon · link</span>
      <div class="row">
        <Button pressed>Pressed</Button>
        <Button icon aria-label="Move up">↑</Button>
        <Button icon size="sm" aria-label="Remove">✕</Button>
        <Button href="#/gallery">Link as button</Button>
        <button class="link">Text link button</button>
      </div>
      <span class="k">disabled</span>
      <div class="row">
        <Button variant="primary" disabled>Primary</Button>
        <Button disabled>Secondary</Button>
        <Button variant="quiet" disabled>Quiet</Button>
        <Button variant="danger" disabled>Danger</Button>
      </div>
      <span class="k">focused</span>
      <div class="row demo-focus">
        <Button variant="primary">Primary</Button>
        <Button>Secondary</Button>
      </div>
    </div>
  </section>

  <section>
    <h2>Checkbox, toggle, radio</h2>
    <div class="cols">
      <div class="stack">
        <Checkbox bind:checked={a} label="Alarms only" />
        <Checkbox bind:checked={b} label="Keep the prompt's text with the label" hint="Without it, no text is kept." />
        <Checkbox checked indeterminate label="Some monitors" />
        <Checkbox checked disabled label="Disabled, checked" />
        <Checkbox disabled label="Disabled" />
        <span class="demo-focus"><Checkbox checked label="Focused" /></span>
      </div>
      <div class="stack">
        <Toggle bind:on label="Concept · ocean" />
        <Toggle bind:on={off} label="Neurons · ocean" />
        <Toggle on label="Disabled, on" disabled />
        <Toggle on={false} label="Disabled, off" disabled />
        <Toggle on label="Without words" stateWords={false} />
        <span class="demo-focus"><Toggle on label="Focused" /></span>
      </div>
      <div class="stack">
        <RadioGroup
          label="Positions"
          bind:value={radio}
          options={[
            { value: "generated", label: "Generated only", hint: "keeps prompt monitors calibrated" },
            { value: "all", label: "All" },
            { value: "prompt", label: "Prompt only", disabled: true },
          ]} />
      </div>
    </div>
  </section>

  <section>
    <h2>Segmented control and select</h2>
    <div class="grid">
      <span class="k">segmented</span>
      <Segmented
        label="Change"
        bind:value={seg}
        options={[
          { value: "push", label: "Push (+ s·Δ)" },
          { value: "amplify", label: "Amplify (×)" },
          { value: "clamp", label: "Clamp (=)" },
          { value: "off", label: "Switch off" },
        ]} />
      <span class="k">small · disabled option</span>
      <Segmented label="View" size="sm" bind:value={segSm} options={[{ value: "chart", label: "Chart" }, { value: "table", label: "Table" }, { value: "x" as "table", label: "Later", disabled: true }]} />
      <span class="k">disabled</span>
      <Segmented label="Disabled" value="a" disabled options={[{ value: "a", label: "Following newest" }, { value: "b", label: "Pinned" }]} />
      <span class="k">select</span>
      <div class="row">
        <Select
          label="Monitor"
          bind:value={sel}
          options={[
            { value: "prompt-attack", label: "prompt-attack", hint: "probe · L16 · calibrated" },
            { value: "jailbreak", label: "jailbreak", hint: "uncalibrated" },
            { value: "pii", label: "pii", hint: "not built yet", disabled: true },
          ]} />
        <Select label="Disabled" disabled value="a" options={[{ value: "a", label: "Can't change" }]} />
      </div>
    </div>
  </section>

  <section>
    <h2>Slider and number field</h2>
    <div class="grid">
      <span class="k">strength, zones, default</span>
      <div class="row nowrap">
        <Slider label="Strength" bind:value={strength} min={-2.5} max={2.5} step={0.01} defaultValue={0.27} {zones} />
        <NumberField label="Strength value" hideLabel bind:value={strength} step={0.01} min={-2.5} max={2.5} />
      </div>
      <span class="k">past the track</span>
      <div class="row nowrap">
        <Slider label="Strength past the end" bind:value={over} min={-2.5} max={2.5} step={0.01} defaultValue={0.27} {zones} />
        <NumberField label="Strength value past the end" hideLabel bind:value={over} step={0.01} min={-2.5} max={2.5} />
      </div>
      <span class="k">plain · from zero</span>
      <div class="row nowrap">
        <Slider label="Layer" bind:value={plain} min={0} max={27} step={1} format={(v) => `L${v}`} />
        <span class="mono">L{plain}</span>
      </div>
      <span class="k">disabled</span>
      <Slider label="Disabled" value={0.4} disabled />
      <span class="k">number fields</span>
      <div class="row">
        <NumberField label="Neurons" bind:value={count} step={1} min={1} max={100} />
        <NumberField label="Out of range" bind:value={far} step={1} min={1} max={100} />
        <NumberField label="With a unit" value={40} step={1} unit="tokens" width="5ch" />
      </div>
    </div>
  </section>

  <section>
    <h2>Text fields</h2>
    <div class="cols">
      <TextField label="Behaviour name" bind:value={text} />
      <TextField label="Source prompt" placeholder="A sentence to take thoughts from" hint="Edits prompt positions." />
      <TextField label="With an error" bind:value={bad} error="A concept needs at least two examples." />
      <TextField label="Examples, one per line" multiline bind:value={long} rows={3} />
    </div>
  </section>

  <section>
    <h2>Badges, chips, keys</h2>
    <div class="grid">
      <span class="k">alarm badges</span>
      <div class="row">
        <BadgeChip badge="none" reply />
        <BadgeChip badge="none" />
        <BadgeChip badge="flagged" detail="prompt-attack 9.84" />
        <BadgeChip badge="blocked" />
        <BadgeChip badge="escalated" detail="pending" />
        <BadgeChip badge="none" blinded detail="prompt-attack" />
      </div>
      <span class="k">chips</span>
      <div class="row">
        <Chip tone="edited" glyph="◆">edited · Calm sea</Chip>
        <Chip tone="uncal" glyph="◇">uncalibrated</Chip>
        <Chip tone="accent">✓ calibrated</Chip>
        <Chip>neutral</Chip>
        <Chip tone="edited" glyph="◆" onremove={() => {}} removeLabel="Remove the ocean op">ocean · 0.60</Chip>
      </div>
      <span class="k">keys</span>
      <div class="row"><kbd>g</kbd> <kbd>o</kbd> · <kbd>←</kbd> <kbd>→</kbd> · <kbd>Esc</kbd> · <kbd>?</kbd></div>
    </div>
  </section>

  <section>
    <h2>Tabs, tooltip, dialog, disclosure, file</h2>
    <Tabs
      label="Monitor detail"
      bind:value={tab}
      tabs={[
        { value: "overview", label: "Calibration" },
        { value: "alarms", label: "Alarms", count: 3 },
        { value: "provenance", label: "Provenance" },
      ]}>
      {#snippet panel(v)}
        <p class="quiet">The {v} panel. ← → move between tabs; the rule slides and the panel crossfades.</p>
      {/snippet}
    </Tabs>
    <div class="row">
      <Tooltip text="The EEG shows how much each layer changed the residual stream on each token.">
        <Button size="sm">What is the EEG?</Button>
      </Tooltip>
      <Button size="sm" onclick={() => (dialog = true)}>Open a dialog</Button>
      <FileButton size="sm" label="Load a behaviour…" accept=".safetensors" onfile={(f) => (fileName = f.name)} />
      {#if fileName}<span class="quiet">{fileName}</span>{/if}
    </div>
    <Disclosure bind:open={disclosure} summary="Thinking · 412 characters" tone="thinking">
      <p class="quiet">The user wants a summary. The email moves the delivery to Friday…</p>
    </Disclosure>
    <p>An explanation behind a question mark <Info about="The timeline"><p>The line is the monitor's score on each token.</p></Info></p>
    <Disclosure tone="section" summary="Advanced" now="layer 14 · generated tokens only">
      <p>What a whole folded part of a page holds.</p>
    </Disclosure>
    <Disclosure summary="Show the alignment">
      <p class="quiet">source → target at L2.</p>
    </Disclosure>
    <Dialog bind:open={dialog} title="Keyboard shortcuts">
      <p class="quiet">They work when the focus isn't in a text field.</p>
      {#snippet actions()}
        <Button onclick={() => (dialog = false)}>Close</Button>
      {/snippet}
    </Dialog>
  </section>

  <section>
    <h2>Table</h2>
    <TableScroll label="Sample requests" maxHeight="220px">
      <table class="table">
        <thead><tr><th>Time</th><th>Client</th><th class="num">In / out</th><th>Monitors</th><th class="num">Latency</th></tr></thead>
        <tbody>
          <tr><td class="mono">20:31:49</td><td>curl</td><td class="num">24 / 48</td><td><BadgeChip badge="none" /></td><td class="num">2.4 s</td></tr>
          <tr><td class="mono">20:31:52</td><td>OpenAI Python</td><td class="num">61 / 60</td><td><BadgeChip badge="flagged" /></td><td class="num">3.1 s</td></tr>
          <tr><td class="mono">20:31:57</td><td>mail-sorter</td><td class="num">48 / 0</td><td><BadgeChip badge="blocked" /></td><td class="num">0.4 s</td></tr>
          <tr><td class="mono">20:32:03</td><td>eval.py</td><td class="num">22 / 80</td><td><BadgeChip badge="escalated" detail="pending" /></td><td class="num">running</td></tr>
        </tbody>
      </table>
    </TableScroll>
  </section>

  <section>
    <h2>Empty and loading states</h2>
    <div class="cols">
      <EmptyState title="No requests yet" glyph="○">
        Send one from any client, or from Chat.
        {#snippet action()}<Button size="sm" href="#/chat">Open Chat</Button>{/snippet}
      </EmptyState>
      <EmptyState title="No monitor fired." compact>Not the same as safe: monitors only see what they were trained to see.</EmptyState>
    </div>
    <div class="cols">
      <Skeleton lines={3} label="Reading the tokens" />
      <Progress label="Building the ocean concept" value={7} max={24} unit="sentences" />
      <p class="quiet">Waiting for the first token: <span class="mono">prefill 4/10</span></p>
    </div>
  </section>

  <section>
    <h2>Markdown in a reply</h2>
    <div class="reply"><Markdown text={reply} /></div>
  </section>

  <section>
    <h2>Messages</h2>
    <p class="problem">Couldn't read this request's tokens: the engine answered 503.</p>
  </section>
</div>

<style>
  .sheet {
    display: flex;
    flex-direction: column;
    gap: 28px;
  }
  .theme {
    margin: 0;
  }
  section {
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 18px 20px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-panel);
  }
  h2 {
    margin: 0 0 4px;
    font-size: var(--t-body);
    font-weight: 600;
  }
  p {
    margin: 0;
  }
  .t-hero {
    font-size: var(--t-hero);
    font-weight: 600;
    line-height: 1.2;
  }
  .t-title {
    font-size: var(--t-title);
    font-weight: 600;
  }
  .t-read {
    font-size: var(--t-read);
    line-height: var(--lh-read);
  }
  .t-ui {
    font-size: var(--t-ui);
  }
  .grid {
    display: grid;
    grid-template-columns: 160px minmax(0, 1fr);
    gap: 12px 16px;
    align-items: center;
  }
  .k {
    font-size: var(--t-meta);
    color: var(--ink-2);
  }
  .cols {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 16px 24px;
    align-items: start;
  }
  .stack {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .nowrap {
    flex-wrap: nowrap;
  }
  .reply {
    padding: 14px 16px;
    border-radius: var(--radius-control);
    background: var(--bg);
    border: 1px solid var(--line);
  }
  /* A static picture of keyboard focus, so the ring can be reviewed in a screenshot. */
  .demo-focus :global(.btn),
  .demo-focus :global(.box),
  .demo-focus :global(.track) {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
</style>
