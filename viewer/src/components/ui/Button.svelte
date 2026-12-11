<script lang="ts">
  // A button in one of four variants: primary (one a view), secondary, quiet and danger (a coral
  // outline, never a fill). With href it is a link that looks like a button.
  import type { Snippet } from "svelte";
  import type { HTMLButtonAttributes } from "svelte/elements";

  type Props = {
    variant?: "primary" | "secondary" | "quiet" | "danger";
    size?: "sm" | "md";
    icon?: boolean;
    pressed?: boolean;
    href?: string;
    el?: HTMLElement | null;
    children: Snippet;
  } & HTMLButtonAttributes;
  let { variant = "secondary", size = "md", icon = false, pressed, href, el = $bindable(null), children, class: extra = "", type = "button", ...rest }: Props = $props();
  const cls = $derived(["btn", variant !== "secondary" ? variant : "", size === "sm" ? "small" : "", icon ? "icon" : "", pressed ? "on" : "", extra].filter(Boolean).join(" "));
</script>

{#if href}
  <a bind:this={el} {href} class={cls}>{@render children()}</a>
{:else}
  <button bind:this={el} {type} class={cls} aria-pressed={pressed} {...rest}>{@render children()}</button>
{/if}
