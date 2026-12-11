<script lang="ts">
  // A reply rendered as markdown. With token starts and a `piece` snippet, every visible run is
  // split at token boundaries and each part rendered by the snippet, so a token stays clickable
  // wherever it lands: in a heading, a list item or a code block. No raw HTML is ever made: every
  // character goes through Svelte's text nodes.
  import type { Snippet } from "svelte";
  import { chunks, parse, type Block, type Inline } from "../lib/markdown";

  let {
    text,
    starts = null,
    piece,
    compact = false,
  }: { text: string; starts?: readonly number[] | null; piece?: Snippet<[number, string]>; compact?: boolean } = $props();

  const tree = $derived(parse(text));
</script>

{#snippet run(from: number, to: number)}
  {#if piece && starts}
    {#each chunks(from, to, starts) as c (c.from)}{@render piece(c.i, text.slice(c.from, c.to))}{/each}
  {:else}{text.slice(from, to)}{/if}
{/snippet}

{#snippet inline(nodes: Inline[])}
  {#each nodes as n, k (k)}{#if n.t === "text"}{@render run(n.from, n.to)}{:else if n.t === "code"}<code>{@render run(n.from, n.to)}</code>{:else if n.t === "br"}<br />{:else if n.t === "strong"}<strong>{@render inline(n.children)}</strong>{:else if n.t === "em"}<em>{@render inline(n.children)}</em>{:else if n.t === "del"}<del>{@render inline(n.children)}</del>{:else if n.t === "link"}<a href={n.href} target="_blank" rel="noopener noreferrer nofollow">{@render inline(n.children)}</a>{/if}{/each}
{/snippet}

{#snippet blocks(list: Block[])}
  {#each list as b, k (k)}
    {#if b.t === "p"}
      <p>{@render inline(b.children)}</p>
    {:else if b.t === "h"}
      <p class="h h{Math.min(b.level, 4)}" role="heading" aria-level={Math.min(6, b.level + 2)}>{@render inline(b.children)}</p>
    {:else if b.t === "list"}
      {#if b.ordered}
        <ol start={b.start}>{#each b.items as item, j (j)}<li>{@render blocks(item)}</li>{/each}</ol>
      {:else}
        <ul>{#each b.items as item, j (j)}<li>{@render blocks(item)}</li>{/each}</ul>
      {/if}
    {:else if b.t === "code"}
      <pre class="code" data-lang={b.lang || undefined}><code>{@render run(b.from, b.to)}</code></pre>
    {:else if b.t === "quote"}
      <blockquote>{@render blocks(b.children)}</blockquote>
    {:else if b.t === "hr"}
      <hr />
    {:else if b.t === "table"}
      <div class="tablewrap">
        <table>
          <thead><tr>{#each b.head as cell, j (j)}<th style:text-align={b.align[j] ?? undefined}>{@render inline(cell)}</th>{/each}</tr></thead>
          <tbody>{#each b.rows as row, r (r)}<tr>{#each row as cell, j (j)}<td style:text-align={b.align[j] ?? undefined}>{@render inline(cell)}</td>{/each}</tr>{/each}</tbody>
        </table>
      </div>
    {/if}
  {/each}
{/snippet}

<div class="md" class:compact>{@render blocks(tree)}</div>

<style>
  .md {
    font-size: var(--t-read);
    line-height: var(--lh-read);
    overflow-wrap: anywhere;
    min-width: 0;
  }
  .md > :global(:first-child),
  .md :global(li > :first-child) {
    margin-top: 0;
  }
  .md > :global(:last-child),
  .md :global(li > :last-child) {
    margin-bottom: 0;
  }
  .md :global(p) {
    margin: 0 0 0.7em;
  }
  .md :global(.h) {
    margin: 1em 0 0.4em;
    font-weight: 600;
    line-height: 1.35;
  }
  .md :global(.h1) {
    font-size: 1.25em;
  }
  .md :global(.h2) {
    font-size: 1.12em;
  }
  .md :global(.h3),
  .md :global(.h4) {
    font-size: 1em;
  }
  .md :global(ul),
  .md :global(ol) {
    margin: 0 0 0.7em;
    padding-left: 1.4em;
  }
  .md :global(li) {
    margin: 0.15em 0;
  }
  .md :global(li::marker) {
    color: var(--ink-2);
  }
  .md :global(code) {
    font-family: var(--font-mono);
    font-size: 0.88em;
    padding: 0.08em 0.3em;
    border-radius: 4px;
    background: var(--raised);
    border: 1px solid var(--line);
  }
  .md :global(pre.code) {
    margin: 0 0 0.8em;
    padding: 10px 12px;
    border-radius: var(--radius-control);
    background: var(--bg);
    border: 1px solid var(--line);
    overflow-x: auto;
    white-space: pre;
    font-size: 0.9em;
    line-height: 1.55;
  }
  .md :global(pre.code code) {
    padding: 0;
    border: none;
    background: none;
    font-size: 1em;
  }
  .md :global(blockquote) {
    margin: 0 0 0.7em;
    padding: 2px 0 2px 12px;
    border-left: 3px solid var(--line-strong);
    color: var(--ink-2);
  }
  .md :global(hr) {
    border: none;
    border-top: 1px solid var(--line);
    margin: 1em 0;
  }
  .md :global(strong) {
    font-weight: 600;
  }
  .md :global(.tablewrap) {
    overflow-x: auto;
    margin: 0 0 0.8em;
  }
  .md :global(table) {
    border-collapse: collapse;
    font-size: 0.93em;
  }
  .md :global(th),
  .md :global(td) {
    border: 1px solid var(--line);
    padding: 4px 10px;
    text-align: left;
  }
  .md :global(th) {
    background: var(--raised);
    font-weight: 600;
  }
  .compact {
    font-size: var(--t-ui);
    line-height: 1.55;
  }
</style>
