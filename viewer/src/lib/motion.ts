// The motion tokens as code, for Svelte's transitions and animations and the canvases' draw loops.
// One source for durations and easing, so CSS (base.css) and script agree. Values never tween:
// these move and fade elements, never the numbers in them.

import { flip } from "svelte/animate";
import type { AnimationConfig } from "svelte/animate";
import type { TransitionConfig } from "svelte/transition";

export const QUICK = 120;
export const STANDARD = 220;
export const SLOW = 400;
// Stagger: 4 ms an item in reading order, capped at 160 ms, so no UI transition passes 380 ms.
export const STAGGER = 4;
export const STAGGER_CAP = 160;

// cubic-bezier as a function of t, solved for x by Newton's method then bisection.
export function bezier(x1: number, y1: number, x2: number, y2: number): (t: number) => number {
  const cx = 3 * x1;
  const bx = 3 * (x2 - x1) - cx;
  const ax = 1 - cx - bx;
  const cy = 3 * y1;
  const by = 3 * (y2 - y1) - cy;
  const ay = 1 - cy - by;
  const sx = (t: number) => ((ax * t + bx) * t + cx) * t;
  const sy = (t: number) => ((ay * t + by) * t + cy) * t;
  const dx = (t: number) => (3 * ax * t + 2 * bx) * t + cx;
  return (x: number) => {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let t = x;
    for (let i = 0; i < 8; i++) {
      const e = sx(t) - x;
      if (Math.abs(e) < 1e-6) return sy(t);
      const d = dx(t);
      if (Math.abs(d) < 1e-6) break;
      t -= e / d;
    }
    let lo = 0;
    let hi = 1;
    t = x;
    while (hi - lo > 1e-6) {
      if (sx(t) < x) lo = t;
      else hi = t;
      t = (lo + hi) / 2;
    }
    return sy(t);
  };
}

export const easeOut = bezier(0.2, 0, 0, 1);
export const easeIn = bezier(0.4, 0, 1, 1);

const query = typeof matchMedia === "function" ? matchMedia("(prefers-reduced-motion: reduce)") : null;
export function reduced(): boolean {
  return query?.matches ?? false;
}

export function stagger(index: number): number {
  return Math.min(STAGGER_CAP, Math.max(0, index) * STAGGER);
}

// An element arriving: a fade and a short rise (4 px by default) from where it came from.
// Reduced motion: one quick fade, no travel.
export function rise(node: Element, { y = 4, x = 0, delay = 0, duration = QUICK }: { y?: number; x?: number; delay?: number; duration?: number } = {}): TransitionConfig {
  if (reduced()) return { duration: QUICK, css: (t) => `opacity: ${t}` };
  const opacity = +getComputedStyle(node).opacity;
  return {
    delay,
    duration,
    easing: easeOut,
    css: (t, u) => `opacity: ${t * opacity}; transform: translate(${u * x}px, ${u * y}px)`,
  };
}

// An element leaving: a quick fade with ease-in. Reduced motion: instant.
export function leave(_node: Element, { duration = QUICK }: { duration?: number } = {}): TransitionConfig {
  if (reduced()) return { duration: 0 };
  return { duration, easing: easeIn, css: (t) => `opacity: ${t}` };
}

// Content swapping in place (a tab's content, a request pane): a crossfade. Same under reduced
// motion, since one quick crossfade is its allowed form.
export function swap(_node: Element, { duration = QUICK, delay = 0 }: { duration?: number; delay?: number } = {}): TransitionConfig {
  return { duration, delay, easing: easeOut, css: (t) => `opacity: ${t}` };
}

// A panel or row opening: height and opacity together, standard. Reduced motion: instant.
export function grow(node: Element, { duration = STANDARD }: { duration?: number } = {}): TransitionConfig {
  if (reduced()) return { duration: 0 };
  const style = getComputedStyle(node);
  const h = parseFloat(style.height);
  const pt = parseFloat(style.paddingTop);
  const pb = parseFloat(style.paddingBottom);
  const mt = parseFloat(style.marginTop);
  const mb = parseFloat(style.marginBottom);
  return {
    duration,
    easing: easeOut,
    css: (t) =>
      `overflow: hidden; opacity: ${Math.min(1, t * 1.5)}; height: ${t * h}px; padding-top: ${t * pt}px; padding-bottom: ${t * pb}px; margin-top: ${t * mt}px; margin-bottom: ${t * mb}px`,
  };
}

// A sheet or banner from an edge.
export function slide(_node: Element, { from = "top", distance = 12, duration = STANDARD }: { from?: "top" | "bottom" | "left" | "right"; distance?: number; duration?: number } = {}): TransitionConfig {
  if (reduced()) return { duration: 0 };
  const axis = from === "top" || from === "bottom" ? "Y" : "X";
  const sign = from === "top" || from === "left" ? -1 : 1;
  return { duration, easing: easeOut, css: (t, u) => `opacity: ${t}; transform: translate${axis}(${sign * u * distance}px)` };
}

// List moves (FLIP): persisting items glide to their new place, standard, ease-out. Reduced
// motion: instant. So is a move no one can see: a long list moves every row for each arrival, and
// each row that starts animating makes the browser lay the page out again.
export function glide(node: Element, fromTo: { from: DOMRect; to: DOMRect }, { delay = 0 }: { delay?: number } = {}): AnimationConfig {
  const seen = (r: DOMRect) => r.bottom > 0 && r.top < innerHeight;
  if (reduced() || (!seen(fromTo.from) && !seen(fromTo.to))) return { duration: 0 };
  return flip(node, fromTo, { duration: STANDARD, easing: easeOut, delay });
}

// Where the last press happened, so an element that a press brings into being (the ops chip)
// can come from the control that caused it. Recorded by a capture listener; stale after 600 ms.
const press = { x: 0, y: 0, at: -1e9, named: false };
function pressed(el: Element, named: boolean): void {
  const r = el.getBoundingClientRect();
  press.x = r.left + r.width / 2;
  press.y = r.top + r.height / 2;
  press.at = performance.now();
  press.named = named;
}

// Names the element that the next arrival comes from, when a press alone doesn't: a message leaves
// the box it was typed in, whether it was sent with the button or with Enter.
export function depart(el: Element | null | undefined): void {
  if (el) pressed(el, true);
}

if (typeof window !== "undefined") {
  window.addEventListener(
    "click",
    (e) => {
      const el = (e.target as Element | null)?.closest("button, [role=switch], [role=radio], label, input");
      if (el) pressed(el, false);
    },
    true,
  );
}

// An element arriving from the control that was just pressed: it travels from there and
// settles, standard, ease-out. With no recent press it rises in as usual. Reduced motion: instant.
// `named`: only from an element given to depart(). `part` is the piece of the node to line up.
export function origin(node: Element, { named = false, part }: { named?: boolean; part?: string } = {}): TransitionConfig {
  if (reduced()) return { duration: 0 };
  if (performance.now() - press.at > 600 || (named && !press.named)) return rise(node);
  const r = ((part && node.querySelector(part)) || node).getBoundingClientRect();
  const dx = press.x - (r.left + r.width / 2);
  const dy = press.y - (r.top + r.height / 2);
  return {
    duration: STANDARD,
    easing: easeOut,
    css: (t, u) => `opacity: ${Math.min(1, t * 2)}; transform: translate(${u * dx}px, ${u * dy}px) scale(${0.85 + 0.15 * t})`,
  };
}

// An error arriving from the control that caused it: 4 px from that control's direction, quick, no
// shake. A reply can take seconds to fail, so the last control pressed counts whatever its age.
export function fromControl(node: Element): TransitionConfig {
  if (reduced()) return { duration: 0 };
  if (press.at < 0) return rise(node);
  const r = node.getBoundingClientRect();
  const dx = press.x - (r.left + r.width / 2);
  const dy = press.y - (r.top + r.height / 2);
  const d = Math.hypot(dx, dy) || 1;
  return rise(node, { x: (4 * dx) / d, y: (4 * dy) / d });
}

// The alternative chosen in the forks list moves to its place at the branch point, and the branch
// marker fades in after it. The text before it is the same, so it stays still.
export function land(token: HTMLElement | null, marker: Element | null): void {
  if (!token || reduced() || !press.named || performance.now() - press.at > 600) return;
  const r = token.getBoundingClientRect();
  const dx = press.x - (r.left + r.width / 2);
  const dy = press.y - (r.top + r.height / 2);
  // Transforms don't apply to inline text; "pre" keeps the token's own leading space.
  const { display, whiteSpace } = token.style;
  token.style.display = "inline-block";
  token.style.whiteSpace = "pre";
  const easing = "cubic-bezier(0.2, 0, 0, 1)";
  const move = token.animate([{ transform: `translate(${dx}px, ${dy}px)`, opacity: 0.6 }, { transform: "none", opacity: 1 }], { duration: STANDARD, easing });
  const restore = () => {
    token.style.display = display;
    token.style.whiteSpace = whiteSpace;
  };
  move.finished.then(restore, restore);
  marker?.animate([{ opacity: 0 }, { opacity: 1 }], { duration: QUICK, delay: STANDARD - QUICK, easing, fill: "backwards" });
}

// Turning a phone reflows the page: each panel glides from where it was to where it is now
// (FLIP). By the time a page hears of the turn it is already laid out again, so the places are
// read beforehand, at most every 200 ms while things move. Reduced motion: none.
export function glideOnTurn(root: HTMLElement, selector: string): () => void {
  const turned = matchMedia("(orientation: portrait)");
  let places = new Map<HTMLElement, DOMRect>();
  let portrait = turned.matches;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const panels = () => [...root.querySelectorAll<HTMLElement>(selector)].filter((el) => !el.parentElement?.closest(selector));
  const note = () => {
    timer = undefined;
    if (turned.matches !== portrait) return; // turning now: keep the places from before it
    places = new Map(panels().map((el) => [el, el.getBoundingClientRect()]));
  };
  const later = () => {
    timer ??= setTimeout(note, 200);
  };
  const seen = (r: DOMRect) => r.width > 0 && r.bottom > 0 && r.top < Math.max(innerHeight, innerWidth);
  const glideAll = () => {
    clearTimeout(timer);
    portrait = turned.matches;
    if (!reduced())
      for (const [el, was] of places) {
        if (!el.isConnected) continue;
        const now = el.getBoundingClientRect();
        if (!seen(was) || !seen(now)) continue;
        el.animate([{ transform: `translate(${was.left - now.left}px, ${was.top - now.top}px)` }, { transform: "none" }], { duration: STANDARD, easing: "cubic-bezier(0.2, 0, 0, 1)" });
      }
    timer = setTimeout(note, STANDARD + 50);
  };
  const size = new ResizeObserver(later);
  size.observe(root);
  addEventListener("scroll", later, { passive: true });
  turned.addEventListener("change", glideAll);
  return () => {
    clearTimeout(timer);
    size.disconnect();
    removeEventListener("scroll", later);
    turned.removeEventListener("change", glideAll);
  };
}
