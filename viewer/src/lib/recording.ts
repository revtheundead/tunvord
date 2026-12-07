// A recorded session: the viewer stream's events with their times, and each request's tokens, so
// the viewer can replay what it showed without an engine (the static demo, or a saved file).
// The format is versioned; a newer minor version only adds fields, and old files keep loading.

import type { Trace } from "./inspect";
import type { Clients, Hello, RequestEvent, SystemSample } from "./types";

export const RECORDING_FORMAT = "tunvord-session";
export const RECORDING_MAJOR = 1;

export type RecordedEvent =
  | { t: number; event: "hello"; data: Hello }
  | { t: number; event: "request"; data: RequestEvent }
  | { t: number; event: "system"; data: SystemSample }
  | { t: number; event: "clients"; data: Clients };

export interface Recording {
  format: typeof RECORDING_FORMAT;
  version: string;
  recorded: number; // when it started, ms since the epoch
  note?: string;
  events: RecordedEvent[]; // t: ms from the start, ascending; the first is a hello
  traces: Record<string, Trace>;
}

// Checks a file's shape before anything reads it. Returns the recording or why it isn't one.
export function parseRecording(json: unknown): Recording | string {
  if (typeof json !== "object" || json === null) return "not a recording";
  const r = json as Partial<Recording>;
  if (r.format !== RECORDING_FORMAT) return "not a tunvord recording";
  const major = Number(String(r.version ?? "").split(".")[0]);
  if (major !== RECORDING_MAJOR) return `a recording of version ${String(r.version)}; this viewer reads ${RECORDING_MAJOR}.x`;
  if (!Array.isArray(r.events) || r.events.length === 0 || r.events[0]?.event !== "hello") return "the recording has no hello event";
  if (r.events.some((e) => typeof e?.t !== "number" || typeof e.event !== "string" || typeof e.data !== "object")) return "an event is damaged";
  if (typeof r.traces !== "object" || r.traces === null) return "the recording has no traces";
  return r as Recording;
}

// The times to replay at: each event's own, with long quiet stretches cut to `maxGap` ms.
export function schedule(events: RecordedEvent[], maxGap = 4000): number[] {
  const out: number[] = [];
  let at = 0;
  let last = events[0]?.t ?? 0;
  for (const e of events) {
    at += Math.min(maxGap, Math.max(0, e.t - last));
    last = e.t;
    out.push(at);
  }
  return out;
}
