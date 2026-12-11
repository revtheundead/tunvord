<script lang="ts">
  import { onDestroy } from "svelte";
  import { QUICK, easeIn, easeOut, reduced } from "../../lib/motion";
  import type { TransitionConfig } from "svelte/transition";

  // A value swap: the old value fades out rising 4 px while the new one fades in, quick. At most
  // two values a second: the latest wins and values in between are skipped here (they stay in
  // the tables). The value itself never tweens. Reduced motion: replaced in place.
  let { value, class: cls = "" }: { value: string | number; class?: string } = $props();

  // svelte-ignore state_referenced_locally
  let shown = $state(value);
  let last = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;

  $effect(() => {
    const v = value;
    if (v === shown) return;
    const wait = last + 500 - performance.now();
    if (timer) clearTimeout(timer);
    if (wait <= 0) apply(v);
    else timer = setTimeout(() => apply(value), wait);
  });
  function apply(v: string | number): void {
    timer = null;
    last = performance.now();
    shown = v;
  }
  onDestroy(() => timer && clearTimeout(timer));

  function enter(_n: Element): TransitionConfig {
    if (reduced()) return { duration: 0 };
    return { duration: QUICK, easing: easeOut, css: (t, u) => `opacity: ${t}; transform: translateY(${u * 4}px)` };
  }
  function exit(_n: Element): TransitionConfig {
    if (reduced()) return { duration: 0 };
    return { duration: QUICK, easing: easeIn, css: (t, u) => `opacity: ${t}; transform: translateY(${-u * 4}px)` };
  }
</script>

<span class="swap {cls}">{#key shown}<span class="v" in:enter out:exit>{shown}</span>{/key}</span>

<style>
  .swap {
    display: inline-grid;
    vertical-align: bottom;
  }
  .v {
    grid-area: 1 / 1;
    white-space: nowrap;
  }
</style>
