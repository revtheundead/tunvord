<script lang="ts">
  import { shortcuts } from "../lib/app.svelte";

  let dialog = $state<HTMLDialogElement | null>(null);
  $effect(() => {
    if (!dialog) return;
    if (shortcuts.open && !dialog.open) dialog.showModal();
    else if (!shortcuts.open && dialog.open) dialog.close();
  });

  const keys: [string[], string][] = [
    [["g", "o"], "Overview"],
    [["g", "c"], "Chat"],
    [["g", "p"], "Playground"],
    [["g", "i"], "Inspect"],
    [["g", "m"], "Monitors"],
    [["/"], "the message box"],
    [["[", "]"], "previous and next request, in Inspect"],
    [["←", "→"], "the token cursor, in Inspect and in a focused Chat reply"],
    [["f"], "follow the newest request"],
    [["Esc"], "close, then clear the cursor"],
    [["?"], "this list"],
  ];
</script>

<dialog bind:this={dialog} aria-labelledby="keys-title" onclose={() => (shortcuts.open = false)}>
  <h2 id="keys-title">Keyboard shortcuts</h2>
  <p class="quiet">They work when the focus isn't in a text field.</p>
  <table>
    <tbody>
      {#each keys as [k, what] (what)}
        <tr>
          <th scope="row">{#each k as key, i (i)}{i ? " " : ""}<kbd class="mono">{key}</kbd>{/each}</th>
          <td>{what}</td>
        </tr>
      {/each}
    </tbody>
  </table>
  <form method="dialog"><button class="btn small">Close</button></form>
</dialog>

<style>
  dialog {
    width: min(440px, calc(100vw - 32px));
    padding: 18px 20px;
    background: var(--raised);
    color: var(--ink);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-panel);
  }
  dialog::backdrop {
    background: rgb(0 0 0 / 0.45);
  }
  h2 {
    margin: 0 0 4px;
    font-size: 15px;
    font-weight: 600;
  }
  table {
    width: 100%;
    margin: 12px 0;
    border-collapse: collapse;
    font-size: 13px;
  }
  th {
    text-align: left;
    font-weight: 400;
    white-space: nowrap;
    padding: 5px 14px 5px 0;
    vertical-align: top;
  }
  td {
    padding: 5px 0;
  }
  kbd {
    display: inline-block;
    min-width: 22px;
    padding: 0 6px;
    border: 1px solid var(--line-strong);
    border-radius: var(--radius-chip);
    text-align: center;
    font-size: 12px;
  }
</style>
