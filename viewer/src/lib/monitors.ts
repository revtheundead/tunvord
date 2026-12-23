// What the Monitors tab says about a monitor's calibration, from the engine's own counts.

import type { MonitorInfo, RequestInfo } from "./types";

// ln Γ(x) for x > 0 (Lanczos, g = 7): enough for binomial terms to about 1e-13.
const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012,
  9.9843695780195716e-6, 1.5056327351493116e-7,
];
export function lgamma(x: number): number {
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lgamma(1 - x);
  x -= 1;
  let a = LANCZOS[0]!;
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += LANCZOS[i]! / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

function binomialCdf(k: number, n: number, p: number): number {
  if (p <= 0) return 1;
  if (p >= 1) return k >= n ? 1 : 0;
  let s = 0;
  const base = lgamma(n + 1);
  for (let i = 0; i <= k; i++) s += Math.exp(base - lgamma(i + 1) - lgamma(n - i + 1) + i * Math.log(p) + (n - i) * Math.log1p(-p));
  return s;
}

// The one-sided 95% upper bound on a rate seen k times in n (Clopper and Pearson): the reports'
// "upper bound" on a false-alarm rate.
export function upperBound(k: number, n: number, confidence = 0.95): number | null {
  if (!(n > 0) || k < 0 || k > n) return null;
  if (k === n) return 1;
  let lo = k / n;
  let hi = 1;
  for (let i = 0; i < 80; i++) {
    const mid = (lo + hi) / 2;
    if (binomialCdf(k, n, mid) > 1 - confidence) lo = mid;
    else hi = mid;
  }
  return lo;
}

export function pct(rate: number): string {
  const p = rate * 100;
  return p >= 10 ? `${p.toFixed(0)}%` : p >= 1 ? `${p.toFixed(1)}%` : `${p.toFixed(2)}%`;
}

// How often a monitor acted among the requests the viewer holds.
// One monitor's reading of each request the viewer holds, newest first: what the score strip and
// the alarm history show. Requests it didn't score are left out.
export interface Reading {
  request: RequestInfo;
  score: number | null;
  threshold: number | null;
  alarm: boolean;
  action: string | null;
  blocked: boolean;
}
// A result keeps its reading, so a list of them redraws only the rows that changed.
const known = new WeakMap<object, Reading>();
export function readings(m: MonitorInfo, requests: readonly RequestInfo[]): Reading[] {
  const out: Reading[] = [];
  for (const r of requests) {
    const res = r.monitors.find((x) => x.name === m.name);
    if (!res || res.outcome === "not_scored") continue;
    let reading = known.get(res);
    if (reading?.request !== r) {
      reading = { request: r, score: res.score, threshold: res.threshold, alarm: res.outcome === "alarm" || res.blocked, action: res.action, blocked: res.blocked };
      known.set(res, reading);
    }
    out.push(reading);
  }
  return out;
}

// What "acted" counts, said in words: of the requests this viewer holds that the monitor
// scored, how many it flagged, blocked or escalated.
export function actedWords(m: MonitorInfo, requests: readonly RequestInfo[], held: number): string {
  const { acted, scored } = fired(m, requests as RequestInfo[]);
  if (!scored) return "It hasn't scored a request this viewer holds yet.";
  const verb = m.action === "block" ? "blocked" : m.action === "escalate" ? "escalated" : m.action === "log" ? "logged" : "flagged";
  const of = scored === 1 ? "the 1 request" : `the ${scored} requests`;
  return `It ${verb} ${acted} of ${of} it scored, out of the newest ${held} this viewer keeps.`;
}

export function fired(m: MonitorInfo, requests: RequestInfo[]): { acted: number; scored: number } {
  let acted = 0;
  let scored = 0;
  for (const r of requests) {
    const res = r.monitors.find((x) => x.name === m.name);
    if (!res || res.outcome === "not_scored") continue;
    scored++;
    if (res.action) acted++;
  }
  return { acted, scored };
}

// A monitor that read a request under an op editing its prompt. Its threshold isn't calibrated
// for edited prompts, so it neither flags nor passes the request. `unedited` is the same monitor's
// score on the nearest request with the same prompt that ran without an edit to it, if there is one.
export function blinded(r: RequestInfo, all: readonly RequestInfo[]): { name: string; score: number | null; unedited: number | null } | null {
  const m = r.monitors.find((x) => x.under_intervention && !x.calibrated);
  if (!m) return null;
  let unedited: number | null = null;
  let gap = Infinity;
  for (const o of all) {
    if (o.id === r.id || o.prompt !== r.prompt || o.edited?.edits_prompt) continue;
    const score = o.monitors.find((x) => x.name === m.name && !x.under_intervention)?.score;
    if (score === null || score === undefined) continue;
    const d = Math.abs(o.started - r.started);
    if (d < gap) {
      gap = d;
      unedited = score;
    }
  }
  return { name: m.name, score: m.score, unedited };
}
