// Numbers and names as the viewer shows them. Missing values show as an en dash, never as zero.

export const MISSING = "–";

export function rate(v: number | undefined): string {
  if (v === undefined) return MISSING;
  return v >= 100 ? v.toFixed(0) : v.toFixed(1);
}

export function bytes(v: number | undefined): string {
  if (v === undefined) return MISSING;
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (v >= 1000 && i < units.length - 1) {
    v /= 1000;
    i++;
  }
  return `${v >= 100 || i === 0 ? v.toFixed(0) : v.toFixed(1)} ${units[i]}`;
}

export function percent(v: number | undefined): string {
  return v === undefined ? MISSING : `${Math.round(v * 100)}%`;
}

export function duration(seconds: number): string {
  const s = Math.floor(seconds);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h} h ${m % 60} min`;
  return `${Math.floor(h / 24)} d ${h % 24} h`;
}

export function clock(ms: number): string {
  return new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
}

export function latency(ms: number | undefined): string {
  if (ms === undefined) return MISSING;
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
}

// A short name for an API client, from its user agent and address.
export function clientName(userAgent: string, address: string): string {
  const ua = userAgent.trim();
  let name: string;
  if (ua === "") name = "unknown client";
  else if (/Mozilla|Chrome|Safari|Firefox/.test(ua)) name = /Mobile|Android|iPhone/.test(ua) ? "phone browser" : "browser";
  else name = ua.split(/[\s/]/)[0] ?? ua;
  const local = address === "127.0.0.1" || address === "::1" || address.startsWith("::ffff:127.");
  return local ? name : `${name} · ${address}`;
}

// The prompt split around a monitor's cause, so the cause can be marked.
export function splitCause(prompt: string, cause: string | undefined): [string, string, string] {
  if (!cause) return [prompt, "", ""];
  const trimmed = cause.trim();
  const at = trimmed === "" ? -1 : prompt.indexOf(trimmed);
  if (at < 0) return [prompt, "", ""];
  return [prompt.slice(0, at), trimmed, prompt.slice(at + trimmed.length)];
}
