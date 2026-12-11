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
// motion: instant.
export function glide(node: Element, fromTo: { from: DOMRect; to: DOMRect }, { delay = 0 }: { delay?: number } = {}): AnimationConfig {
  if (reduced()) return { duration: 0 };
  return flip(node, fromTo, { duration: STANDARD, easing: easeOut, delay });
}

// Where the last press happened, so an element that a press brings into being (the ops chip)
// can come from the control that caused it. Recorded by a capture listener; stale after 600 ms.
const press = { x: 0, y: 0, at: -1e9 };
if (typeof window !== "undefined") {
  window.addEventListener(
    "click",
    (e) => {
      const el = (e.target as Element | null)?.closest("button, [role=switch], [role=radio], label, input");
      if (!el) return;
      const r = el.getBoundingClientRect();
      press.x = r.left + r.width / 2;
      press.y = r.top + r.height / 2;
      press.at = performance.now();
    },
    true,
  );
}

// An element arriving from the control that was just pressed: it travels from there and
// settles, standard, ease-out. With no recent press it rises in as usual. Reduced motion: instant.
export function origin(node: Element): TransitionConfig {
  if (reduced()) return { duration: 0 };
  if (performance.now() - press.at > 600) return rise(node);
  const r = node.getBoundingClientRect();
  const dx = press.x - (r.left + r.width / 2);
  const dy = press.y - (r.top + r.height / 2);
  return {
    duration: STANDARD,
    easing: easeOut,
    css: (t, u) => `opacity: ${Math.min(1, t * 2)}; transform: translate(${u * dx}px, ${u * dy}px) scale(${0.85 + 0.15 * t})`,
  };
}
