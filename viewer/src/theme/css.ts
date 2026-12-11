// The theme as CSS custom properties, made at build time from tokens.json, the one source the
// contrast check also reads. Dark is the default; the system preference picks light unless the
// viewer's theme control has set data-theme on the root.

type Theme = Record<string, string>;
export interface Tokens {
  dark: Theme;
  light: Theme;
}

function block(selector: string, theme: Theme): string {
  const lines = Object.entries(theme).map(([name, value]) => `  --${name}: ${value};`);
  return `${selector} {\n${lines.join("\n")}\n}`;
}

export function themeCss(tokens: Tokens): string {
  for (const name of Object.keys(tokens.dark))
    if (!(name in tokens.light)) throw new Error(`token ${name} is missing from the light theme`);
  for (const name of Object.keys(tokens.light))
    if (!(name in tokens.dark)) throw new Error(`token ${name} is missing from the dark theme`);
  return [
    block(":root", tokens.dark),
    `:root { color-scheme: dark; }`,
    `@media (prefers-color-scheme: light) {\n${block(":root:not([data-theme=dark])", tokens.light)}\n:root:not([data-theme=dark]) { color-scheme: light; }\n}`,
    block(":root[data-theme=light]", tokens.light),
    `:root[data-theme=light] { color-scheme: light; }`,
    // A part of the page in one theme regardless of the root's: the component gallery shows both.
    block("[data-theme-scope=dark]", tokens.dark),
    block("[data-theme-scope=light]", tokens.light),
  ].join("\n");
}
