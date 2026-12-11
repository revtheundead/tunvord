<script lang="ts">
  import { live } from "../lib/app.svelte";
  import { bytes, MISSING, percent, rate } from "../lib/format";
  import Swap from "./ui/Swap.svelte";

  // Always visible, in the same order as `tunvord top`. A value the engine can't read shows a
  // dash with the reason, never a zero.
  const s = $derived(live.system);
  let open = $state(false);

  const kv = $derived(s && s.kv_blocks_total > 0 ? s.kv_blocks_used / s.kv_blocks_total : undefined);
  const engine = $derived(live.engine);
  // No request running: a rate of 0.0 would read as a measurement, so the strip says so in words.
  const idle = $derived(s !== null && s !== undefined && s.streams_active === 0);
  const temp = $derived(s && s.cpu_temperature_celsius !== undefined ? `${Math.round(s.cpu_temperature_celsius)} °C` : MISSING);
  const throttle = $derived(!s || s.cpu_throttled === undefined ? "" : s.cpu_throttled ? " · throttled" : " · not throttled");
  const unreadable = "This machine doesn't let the engine read it";
</script>

<section class="strip" class:open aria-label="Engine statistics">
  <div class="frame inner">
  <button class="toggle" aria-expanded={open} onclick={() => (open = !open)}>
    <span class="st"><span>decode</span>{@render tokRate(s?.decode_tokens_per_s)}</span>
    <span class="st phone-only"><span>temp</span>{@render tempValue()}</span>
    <span class="more phone-only" aria-hidden="true">{open ? "less" : "more"}</span>
  </button>
  <span class="st rest first"><span>prefill</span>{@render tokRate(s?.prefill_tokens_per_s)}</span>
  <span class="st rest"><span>req/min</span><span class="v mono"><Swap value={s ? s.requests_per_minute : MISSING} /></span></span>
  <span class="st rest"><span>streams</span>{#if s}<span class="v"><span class="mono"><Swap value={s.streams_active} /></span> active · <span class="mono"><Swap value={s.streams_queued} /></span> queued</span>{:else}<span class="v">{MISSING}</span>{/if}</span>
  <span class="st rest"><span>KV</span><span class="v mono"><Swap value={percent(kv)} /></span></span>
  <span class="st rest"><span>mem</span><span class="v mono" title={s && s.resident_memory_bytes === undefined ? unreadable : undefined}><Swap value={bytes(s?.resident_memory_bytes)} /></span></span>
  <span class="st rest"><span>CPU</span><span class="v mono" title={s && s.cpu_utilisation === undefined ? unreadable : undefined}><Swap value={percent(s?.cpu_utilisation)} /></span></span>
  <span class="st rest desk-only"><span>temp</span>{@render tempValue()}</span>
  {#if engine}
    <span class="st rest phone-only engine"><span>model</span><span class="v mono">{engine.model}{engine.file_type ? ` · ${engine.file_type}` : ""}</span></span>
    <span class="st rest phone-only engine"><span>CPU path</span><span class="v mono">{engine.isa.toUpperCase()} · {engine.threads} threads</span></span>
  {/if}
  </div>
</section>

{#snippet tokRate(v: number | undefined)}
  {#if !s}<span class="v">{MISSING}</span>
  {:else if idle}<span class="v">idle</span>
  {:else}<span class="v mono"><Swap value={rate(v)} /> tok/s</span>{/if}
{/snippet}

{#snippet tempValue()}
  {#if temp === MISSING}<span class="v" title={unreadable}>{MISSING}</span>
  {:else}<span class="v"><span class="mono"><Swap value={temp} /></span>{throttle}</span>{/if}
{/snippet}

<style>
  .strip {
    background: var(--surface);
    border-bottom: 1px solid var(--line);
  }
  .inner {
    display: flex;
    font-variant-numeric: tabular-nums;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 24px;
    padding-block: 7px;
    font-size: var(--t-meta);
  }
  .toggle {
    all: unset;
    display: contents;
  }
  .st {
    display: flex;
    gap: 6px;
    align-items: baseline;
    white-space: nowrap;
  }
  .st > span:first-child {
    color: var(--ink-2);
  }
  .v {
    color: var(--ink);
  }
  .first {
    order: -1;
  }
  .phone-only {
    display: none;
  }
  @media (max-width: 720px) {
    .toggle {
      all: unset;
      display: flex;
      gap: 18px;
      width: 100%;
      cursor: pointer;
      min-height: 32px;
      align-items: center;
    }
    .phone-only {
      display: flex;
    }
    .desk-only {
      display: none;
    }
    .more {
      margin-left: auto;
      color: var(--accent);
    }
    .rest {
      display: none;
    }
    .first {
      order: 0;
    }
    .open .rest {
      display: flex;
    }
    .open .rest.desk-only {
      display: none;
    }
    .open .rest.engine {
      display: flex;
      width: 100%;
    }
  }
</style>
