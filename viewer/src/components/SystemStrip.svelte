<script lang="ts">
  import { live } from "../lib/app.svelte";
  import { bytes, MISSING, percent, rate } from "../lib/format";

  // Always visible, in the same order as `tunvord top`. A value the engine can't read shows a
  // dash with the reason, never a zero.
  const s = $derived(live.system);
  let open = $state(false);

  const kv = $derived(s && s.kv_blocks_total > 0 ? s.kv_blocks_used / s.kv_blocks_total : undefined);
  const temp = $derived.by(() => {
    if (!s || s.cpu_temperature_celsius === undefined) return MISSING;
    const state = s.cpu_throttled === undefined ? "" : s.cpu_throttled ? " · throttled" : " · not throttled";
    return `${Math.round(s.cpu_temperature_celsius)} °C${state}`;
  });
  const unreadable = "This machine doesn't let the engine read it";
</script>

<section class="strip mono" class:open aria-label="Engine statistics">
  <button class="toggle" aria-expanded={open} onclick={() => (open = !open)}>
    <span class="st"><span>decode</span><span>{rate(s?.decode_tokens_per_s)} tok/s</span></span>
    <span class="st phone-only"><span>temp</span><span title={temp === MISSING ? unreadable : undefined}>{temp}</span></span>
    <span class="more phone-only" aria-hidden="true">{open ? "less" : "more"}</span>
  </button>
  <span class="st rest first"><span>prefill</span><span>{rate(s?.prefill_tokens_per_s)} tok/s</span></span>
  <span class="st rest"><span>req/min</span><span>{s ? s.requests_per_minute : MISSING}</span></span>
  <span class="st rest"><span>streams</span><span>{s ? `${s.streams_active} active · ${s.streams_queued} queued` : MISSING}</span></span>
  <span class="st rest"><span>KV</span><span>{percent(kv)}</span></span>
  <span class="st rest"><span>mem</span><span title={s && s.resident_memory_bytes === undefined ? unreadable : undefined}>{bytes(s?.resident_memory_bytes)}</span></span>
  <span class="st rest"><span>CPU</span><span title={s && s.cpu_utilisation === undefined ? unreadable : undefined}>{percent(s?.cpu_utilisation)}</span></span>
  <span class="st rest desk-only"><span>temp</span><span title={temp === MISSING ? unreadable : undefined}>{temp}</span></span>
</section>

<style>
  .strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 22px;
    padding: 7px 20px;
    font-size: 12px;
    background: var(--surface);
    border-bottom: 1px solid var(--line);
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
  .st span:first-child {
    color: var(--ink-2);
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
  }
</style>
