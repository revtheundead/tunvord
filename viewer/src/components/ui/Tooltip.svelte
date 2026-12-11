<script lang="ts">
  // A tooltip: one plain sentence about the control it wraps. It shows on hover after a short wait,
  // at once on keyboard focus, and Esc hides it. It fades in with a 4 px rise from the control
  // (quick). The control names the tooltip with aria-describedby, so it is read out too.
  import { onMount, type Snippet } from "svelte";
  import { leave, rise } from "../../lib/motion";

  let { text, children, placement = "top" }: { text: string; children: Snippet; placement?: "top" | "bottom" } = $props();
  const id = $props.id();
  let wrap = $state<HTMLElement | null>(null);
  let shown = $state(false);
  let pos = $state({ x: 0, y: 0, below: false });
  let timer: ReturnType<typeof setTimeout> | undefined;

  onMount(() => {
    const target = wrap?.querySelector<HTMLElement>("button, a, input, [tabindex]") ?? wrap?.firstElementChild;
    if (target) {
      const had = target.getAttribute("aria-describedby");
      target.setAttribute("aria-describedby", had ? `${had} ${id}` : id);
    }
  });
  function place(): void {
    const r = (wrap?.firstElementChild ?? wrap)?.getBoundingClientRect();
    if (!r) return;
    const below = placement === "bottom" || r.top < 60;
    pos = { x: Math.max(8, Math.min(innerWidth - 8, r.left + r.width / 2)), y: below ? r.bottom + 6 : r.top - 6, below };
  }
  function show(wait: number): void {
    clearTimeout(timer);
    timer = setTimeout(() => {
      place();
      shown = true;
    }, wait);
  }
  function hide(): void {
    clearTimeout(timer);
    shown = false;
  }
</script>

<svelte:window onkeydown={(e) => e.key === "Escape" && shown && hide()} onscroll={hide} />

<span
  class="tip-wrap"
  bind:this={wrap}
  onpointerenter={() => show(400)}
  onpointerleave={hide}
  onfocusin={(e) => (e.target as HTMLElement).matches(":focus-visible") && show(0)}
  onfocusout={hide}
  role="presentation">
  {@render children()}
</span>
<span {id} role="tooltip" class="tip" class:shown class:below={pos.below} style:left="{pos.x}px" style:top="{pos.y}px">
  {#if shown}<span class="inner" in:rise={{ y: pos.below ? -4 : 4 }} out:leave>{text}</span>{:else}<span class="sr">{text}</span>{/if}
</span>

<style>
  .tip-wrap {
    display: inline-flex;
  }
  .tip {
    position: fixed;
    z-index: 50;
    pointer-events: none;
    transform: translate(-50%, -100%);
  }
  .tip.below {
    transform: translate(-50%, 0);
  }
  .inner {
    display: block;
    max-width: 280px;
    padding: 6px 10px;
    border-radius: var(--radius-control);
    background: var(--raised);
    border: 1px solid var(--line-strong);
    box-shadow: 0 8px 22px rgb(0 0 0 / 0.25);
    color: var(--ink);
    font-size: var(--t-meta);
    line-height: 1.45;
  }
</style>
