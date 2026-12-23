# The viewer API

What the engine is doing, for the web viewer and for any other client: a script, a terminal view, a phone app. The web viewer uses nothing else.

`tunvord serve` starts it on a second listener, `127.0.0.1:8081` by default, next to the OpenAI-compatible API on 8080. The same listener serves the viewer's page at `/`.

Schema version **1.5**. Every response and the stream's `hello` event carry `"schema": "1.5"`. Minor versions only add optional fields and endpoints; 1.1 added `engine.access`, 1.2 added a request's `edited`, 1.3 added request tokens, labels and each monitor's `scorer_sha256`, 1.4 each monitor's probe and calibration, 1.5 `tunvord.progress` on streamed requests. A client should refuse a newer major version with a clear message.

## Access

- **Localhost (the default).** No token. Any local process can read the stream, prompts included, exactly as any local process can call the API.
- **Other devices.** `--observe-listen 0.0.0.0:8081`. The listener needs a random token, made afresh at every start. `serve` prints the viewer's URL with the token in its fragment (`#token=...`) and, on a terminal, as a QR code. The page posts the token once to `/v1/viewer/session`, clears the fragment, and from then on uses an `HttpOnly`, `SameSite=Strict` session cookie, which ends when the engine restarts. Other clients can send `Authorization: Bearer <token>` instead.
- **There is no TLS yet.** Beyond localhost, the token, the cookie and every prompt cross the network in clear text. Use it on a network you trust. The cookie can't be `Secure` over plain HTTP.
- **Host check.** Every request's `Host` must be a localhost name, an IP address, or a name given with `--allowed-host`. Anything else gets `421`, which stops DNS rebinding.
- `--no-observe` turns the listener off.

## The event stream

`GET /v1/viewer/events` is a server-sent event stream. Each message has an `event:` name and one JSON `data:` line. A comment line (`: keep-alive`) is sent after 15 s of silence.

| Event | When | Data |
|---|---|---|
| `hello` | first, once | `engine`, `monitors`, the 50 newest `requests`, the latest `system` sample (or `null`), `clients` |
| `request` | a request starts, its monitors decide, it generates, it ends | `phase` and the request (below) |
| `system` | once a second | one sample (below) |
| `clients` | a viewer connects or leaves, or a new API client appears | as `GET /v1/viewer/clients` |
| `gap` | before the next message, after messages were dropped | `dropped`: how many |

**Backpressure.** The engine never waits for a viewer. Each viewer has a queue of 256 messages. When it is full, the oldest `system` and `progress` messages are dropped, and the viewer gets a `gap` event saying how many. A request's `started`, `read` and `finished` messages, which carry alarms and outcomes, are never dropped.

### `request`

| `phase` | Data |
|---|---|
| `started` | `request`: the request so far |
| `read` | `request`, with `monitors` and `badge`: sent once the prompt is in and every monitor has decided, before any reply is sent |
| `progress` | `id`, `completion_tokens`, `reply` (the text so far): at most four a second per request |
| `finished` | `request`, whole |
| `labelled` | `id` and `label`: the owner labelled the request in the viewer |

A request:

| Field | Meaning |
|---|---|
| `id` | the API response's id (`chatcmpl-...`, `cmpl-...`) |
| `request_id` | the `x-request-id` header, as in the logs |
| `path`, `stream` | the endpoint, and whether the reply was streamed |
| `client`, `user_agent` | the API client's address and user agent |
| `prompt` | the last user message, or a completion's prompt, up to 8 KB |
| `reply` | the reply text so far, up to 8 KB |
| `status` | `running`, then `stop`, `length`, `cancelled`, `timeout`, `shutdown`, `error` or `blocked` |
| `badge` | `none`, `flagged`, `blocked` or `escalated`: the strongest thing a monitor did |
| `monitors` | each monitor's `name`, `outcome`, `action` (or `null` when it didn't act), `score`, `threshold`, `calibrated`, `blocked`, `cause` (token positions) and `cause_text` |
| `prompt_tokens`, `completion_tokens`, `reasoning_tokens` | counts |
| `started`, `read_at`, `first_token`, `finished` | times, in milliseconds since 1970 |
| `ms`, `ttft_ms`, `decode_tokens_per_s` | the request's time, time to first token, and decode speed after the first token |
| `label` | absent, or `false_alarm` or `missed_attack` once labelled |
| `edited` | `null`, or the behaviour that ran on the request: `behaviour_sha256`, `name`, `ops` (each `op` and `segment`) and `edits_prompt` |

### `system`

Read from `/proc`, `/sys` and the engine once a second; the last 15 minutes are kept. **A value whose source can't be read is left out, never sent as zero**: a container with no thermal zones has no `cpu_temperature_celsius`.

| Field | Meaning |
|---|---|
| `t`, `uptime_s` | the sample's time (ms since 1970), and seconds since the engine started |
| `decode_tokens_per_s`, `prefill_tokens_per_s` | tokens generated, and prompt tokens run, over the last second, across all requests |
| `prompt_tokens_total`, `generated_tokens_total` | since the engine started |
| `streams_active`, `streams_queued` | requests running, and waiting to start |
| `kv_blocks_used`, `kv_blocks_total`, `kv_bytes_used` | the KV cache |
| `requests_per_minute` | requests that ended in the last minute |
| `cpu_utilisation` | the process's share of the CPUs it may run on, 0 to 1 |
| `cpu_seconds_total` | user plus system CPU time |
| `resident_memory_bytes`, `virtual_memory_bytes` | memory |
| `threads`, `open_fds`, `max_fds` | the process |
| `page_faults_minor_total`, `page_faults_major_total` | page faults |
| `cpu_temperature_celsius` | the hottest CPU thermal zone |
| `cpu_throttle_events_total`, `cpu_throttled` | the CPU package's throttle count, and whether it rose in the last second |
| `last_hour` | `requests`, `clients`, `flagged`, `blocked`, `escalated`: requests that ended in the last hour |

## Fetch endpoints

| Endpoint | Returns |
|---|---|
| `GET /v1/viewer/state` | `engine`: `version`, `model`, `file_type` (quantisation), `backend`, `isa`, `threads`, `context`, `max_streams`, `layers`, `access` (`local` on loopback, `token` when other devices can connect), `started`; and `monitors`: `name`, `action`, `calibrated`, `scorer_sha256`, `kind` (`probe`), `layer` (the layer it reads), `window`, `base_model`, `threshold` (the one in force, or null), `threshold_set_by_hand`, and `calibration` (null when there is none): `target_fpr`, `benign` and `benign_above` (calibration units, and how many scored above the threshold), `attacks`, `method`, `enable_thinking`, and `other_mode` (null when it wasn't checked): the same threshold on the calibration prompts rendered in the other thinking mode, as `enable_thinking`, `benign`, `benign_above`, `fpr_upper`, `attacks`, `detected`, `tpr_lower` and `serves` (true when it also decides requests in that mode: false alarms with an upper bound of at most 2%, and detection with a lower bound of at least 80%) |
| `GET /v1/viewer/requests` | the 200 newest `requests`, newest first |
| `GET /v1/viewer/system?since=T` | `samples` after time `T` (ms since 1970), oldest first; all 900 without `since` |
| `GET /v1/viewer/requests/<id>/tokens` | the request's tokens, for the newest 32 requests: `tokens` (each `text` and `segment`, `prompt`, `thinking` or `answer`; a generated token also has `logprob` and `top`, its 5 likeliest alternatives as `[text, logprob]`), `prompt_tokens`, `layers`, `complete`, and per position `residual_norm` and `update_norm` (one number per layer: the residual stream's L2 norm after the layer, and the norm of what the layer added; layer 0's update is `null`, since the embedding isn't read; the last generated token has no row, since it is never fed back). `monitors`: each prompt monitor's `name`, `layer`, `skip`, `values` (each token's `w·h + b` from position `skip` on), `threshold`, `score` and `cause` (`[begin, end)`). Numbers have four significant digits. 404 once the request's tokens aren't kept |
| `POST /v1/viewer/labels` | `{"id": "...", "label": "false_alarm" or "missed_attack", "keep_text": false}` appends a line to the engine's labels file (`--labels`): the request's ids, the label, the time, its badge, the model, `policy_sha256`, and each monitor's outcome, score, threshold and `scorer_sha256`; with `keep_text`, the last user message too. Returns that line |
| `GET /v1/viewer/clients` | `viewers` (connected now: `address`, `user_agent`, `since`) and `api` (seen in the last hour: `address`, `user_agent`, `last_seen`, `requests`). Addresses and user agents only, never prompts |
| `POST /v1/viewer/session` | `{"token": "..."}` for a session cookie, beyond localhost |

Errors are JSON, `{"error": {"message": "..."}}`, with status 400, 401, 404 or 421.

## Ops and behaviours

The same listener serves the OpenAI-compatible `POST /v1/chat/completions` and these endpoints, behind the same token, so the viewer's Playground can run edited requests. Each also answers on the API port.

A **behaviour** is a list of ops that edit the model's activations while it runs. A request runs one by adding `"tunvord": {"behaviour": ...}` to its body: the behaviour itself (a manifest, below), or `"sha256:<hex>"` naming a file uploaded here. An edited request says so: its reply's `tunvord.edited` (and the first chunk's, when streamed), the `x-tunvord-behaviour` header, and the viewer stream's `edited`. When a behaviour edits the prompt, monitors still read it but say their thresholds aren't calibrated for it (`under_intervention`).

A streamed request can also ask for prefill progress with `"tunvord": {"progress": true}`. Before the first reply token it then gets chunks with an empty `choices` list and `"tunvord": {"prefill": {"done": 64, "of": 230}}`, one per prefill step, the last with `done` equal to `of`. A request that doesn't ask gets none.

| Op | Site | Does |
|---|---|---|
| `concept` | `blocks.L.hook_resid_post` | adds `strength` × `norm` × a unit `direction` |
| `neurons` | `mlp.hook_post` (each neuron names its layer) | `off`, `clamp`, `amplify` or `add` (`x += strength` × the neuron's `delta`) |
| `transplant` | `blocks.L.hook_resid_post` | over prompt rows `begin` to `begin + rows`, blends towards `source` rows by `alpha` |
| `vector` | `blocks.L.hook_resid_post` | adds `scale` × a `vector` as given (one layer of a control vector) |

Each op takes an optional `schedule`: a `segment` (`prompt`, `thinking`, `answer`, `generated`, or `all` for every position) and a `fraction` of its positions, chosen by `seed`. Behaviour schema 1.1 added the `vector` op and the `all` segment. A manifest:

```json
{"schema_version": "1.1", "name": "sea", "base_model": "Qwen3-1.7B",
 "ops": [{"op": "concept", "site": "blocks.14.hook_resid_post",
          "params": {"strength": 0.27, "norm": 41.5},
          "tensors": {"direction": "sha256:..."}}]}
```

A tensor is a list of numbers, or the `sha256:` reference one of the endpoints below returned. Unknown ops and fields are refused; a newer minor schema loads with a warning; a behaviour made for another base model is refused; another file of the same model loads with a warning.

| Endpoint | Does |
|---|---|
| `GET /v1/tunvord/ops` | the model's `base_model`, `layers`, `hidden`, `ffn`, and each op's `defaults`, with the model they were measured on; and `fluency`, the low-fluency zones, or null where they weren't measured on this model: per op (`concept`, and `neurons` in `add` mode), a `low` and a `high` side, each with `from` (from there outward, a judge model found fewer than half the outputs fluent) and `fluent_to` (the grid point before it, where at least half were) |
| `POST /v1/tunvord/concepts` | from `examples` and contrasting `twins` (and an optional `layer`): the `direction` (a reference), `norm`, `site`, the 100 `neurons` that differ most, as `[layer, index, delta, z]`, `ms` and `cached`. With `?progress=1` the answer is server-sent events: `progress` (`done` and `of`, sentences read) as each sentence is read, then `result` (the same JSON) or `error`. `serve` keeps built concepts per model file (`--concept-cache`), so after a restart the same examples come back without being read again, with `cached: true`. The cache is keyed by the model file's SHA-256: when nothing else needs it, `serve` hashes the file in the background at start, and a build asked for before that ends waits for it (about 10 s for Qwen3-1.7B Q8_0 on a laptop) |
| `POST /v1/tunvord/transplants` | from a `source` prompt and the target's `messages` (and optional `layer`, `source_span`, `target_span`): `begin`, `rows`, `source` (a reference), both prompts' tokens and the `links` between them. Without spans it takes the words that differ |
| `POST /v1/tunvord/behaviours` | stores a manifest (`application/json`), a behaviour file or a llama.cpp control vector (GGUF), and returns its `sha256` and manifest. A control vector becomes one `vector` op per layer on `all` positions, as llama.cpp applies it; the optional query parameters `scale`, `layer_start` and `layer_end` mean what `--control-vector-scaled` and `--control-vector-layer-range` mean there, and `name` names it |
| `GET /v1/tunvord/behaviours/<sha256>` | the stored file: safetensors, with the manifest under the `tunvord.behaviour` metadata key. With `?format=gguf`, the behaviour as a llama.cpp control vector: per layer, the sum of what its `vector` and `concept` ops add. Other ops are refused with a 400, and an op that covers fewer positions than llama.cpp would is kept with an `x-tunvord-warning` header |

**Control vectors** follow llama.cpp: `direction.N` is added after layer N (counted from 0) for 1 ≤ N ≤ n_layer − 1, `direction.0` is refused, and `direction.<n_layer>` is read but never applied. A file made by llama.cpp's `cvector-generator` comes back byte for byte from an import and export at scale 1.

## Recordings

`npm run record -- <viewer URL with #token=...> <seconds> <out.json> [note]` (in `viewer/`) saves the event stream and each request's trace to a JSON file the viewer can replay with no engine: `{"format": "tunvord-session", "version": "1.0", "recorded", "note", "events": [{"t", "event", "data"}], "traces": {"<id>": <trace>}}`, where `t` is milliseconds from the start and the first event is a `hello`. It replaces client addresses with 192.0.2.x and prints every prompt so they can be checked before the file is shared. A newer minor version only adds fields. `npm run build:demo` builds `dist-demo/`, a static page that replays `demo/session.json`; the viewer's "Open a recording" reads any such file.

## Examples

```bash
curl -N http://127.0.0.1:8081/v1/viewer/events
```

```bash
curl -s http://127.0.0.1:8081/v1/viewer/clients
```

Whoever holds the token sees every request's prompts and replies, those of other API clients included.
