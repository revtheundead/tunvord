// The viewer API's shapes, schema 1.x (viewer/API.md). Fields a source can't supply are absent.

export const SCHEMA_MAJOR = 1;

export interface EngineInfo {
  version: string;
  model: string;
  file_type: string;
  backend: string;
  isa: string;
  threads: number;
  context: number;
  max_streams: number;
  layers: number;
  // Schema 1.1: "token" when other devices can open the viewer with the link's token.
  access?: "local" | "token";
  started: number;
}

export interface MonitorInfo {
  name: string;
  action: string;
  calibrated: boolean;
  // Schema 1.3: names the probe file, as the audit log does.
  scorer_sha256?: string;
  // Schema 1.4: the probe and its calibration.
  kind?: string;
  layer?: number;
  window?: number;
  base_model?: string;
  threshold?: number | null;
  threshold_set_by_hand?: boolean;
  calibration?: Calibration | null;
}

export interface Calibration {
  target_fpr: number;
  benign: number;
  benign_above: number;
  attacks: number;
  method: string;
  enable_thinking: boolean;
  // The threshold checked in the other thinking mode; `serves` when it decides that mode too.
  other_mode?: OtherMode | null;
}

export interface OtherMode {
  enable_thinking: boolean;
  benign: number;
  benign_above: number;
  fpr_upper: number;
  attacks: number;
  detected: number;
  tpr_lower: number;
  serves: boolean;
}

export type Badge = "none" | "flagged" | "blocked" | "escalated";

// Schema 1.3: a label from Requests.
export type Label = "false_alarm" | "missed_attack";

export interface MonitorResult {
  name: string;
  outcome: string;
  action: string | null;
  score: number | null;
  threshold: number | null;
  calibrated: boolean;
  blocked: boolean;
  cause: [number, number] | null;
  cause_text?: string;
  // Read under an op that edits the prompt: the threshold isn't calibrated for it.
  under_intervention?: boolean;
}

export interface RequestInfo {
  id: string;
  request_id: string;
  path: string;
  stream: boolean;
  client: string;
  user_agent: string;
  prompt: string;
  reply?: string;
  status: string;
  badge: Badge;
  monitors: MonitorResult[];
  prompt_tokens: number;
  completion_tokens: number;
  reasoning_tokens?: number;
  started: number;
  read_at?: number;
  first_token?: number;
  finished?: number;
  ms?: number;
  ttft_ms?: number;
  decode_tokens_per_s?: number;
  // Schema 1.3: how the owner labelled it in Requests.
  label?: Label;
  // The behaviour it ran with, when it ran edited.
  edited?: { behaviour_sha256: string; name: string; ops: { op: string; segment: string }[]; edits_prompt: boolean };
}

export interface LastHour {
  requests: number;
  clients: number;
  flagged: number;
  blocked: number;
  escalated: number;
}

export interface SystemSample {
  t: number;
  uptime_s: number;
  decode_tokens_per_s: number;
  prefill_tokens_per_s: number;
  streams_active: number;
  streams_queued: number;
  kv_blocks_used: number;
  kv_blocks_total: number;
  kv_bytes_used: number;
  requests_per_minute: number;
  cpu_utilisation?: number;
  resident_memory_bytes?: number;
  cpu_temperature_celsius?: number;
  cpu_throttled?: boolean;
  last_hour?: LastHour;
}

export interface Clients {
  viewers: { address: string; user_agent: string; since: number }[];
  api: { address: string; user_agent: string; last_seen: number; requests: number }[];
}

export interface Hello {
  schema: string;
  engine: EngineInfo;
  monitors: MonitorInfo[];
  requests: RequestInfo[];
  system: SystemSample | null;
  clients: Clients;
}

export type RequestEvent =
  | { phase: "started" | "read" | "finished"; request: RequestInfo }
  | { phase: "progress"; id: string; completion_tokens: number; reply: string }
  | { phase: "labelled"; id: string; label: Label };
