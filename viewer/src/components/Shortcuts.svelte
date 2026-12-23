<script lang="ts">
  import { shortcuts } from "../lib/app.svelte";
  import Dialog from "./ui/Dialog.svelte";
  const keys: [string[], string][] = [
    [["g", "o"], "Overview"],
    [["g", "c"], "Chat"],
    [["g", "p"], "Playground"],
    [["g", "r"], "Requests"],
    [["g", "m"], "Monitors"],
    [["/"], "the message box"],
    [["[", "]"], "previous and next request, in Requests"],
    [["←", "→"], "the token cursor, in Requests and in a focused Chat reply"],
    [["f"], "follow the newest request"],
    [["Esc"], "close, then clear the cursor"],
    [["?"], "this list"],
  ];
</script>

<Dialog bind:open={shortcuts.open} title="Keyboard shortcuts">
  <p class="quiet">They work when the focus isn't in a text field.</p>
  <table>
    <tbody>
      {#each keys as [k, what] (what)}
        <tr>
          <th scope="row">{#each k as key, i (i)}{i ? " " : ""}<kbd>{key}</kbd>{/each}</th>
          <td>{what}</td>
        </tr>
      {/each}
    </tbody>
  </table>
</Dialog>

<style>
  table {
    width: 100%;
    margin: 12px 0 0;
    border-collapse: collapse;
    font-size: var(--t-ui);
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
</style>
