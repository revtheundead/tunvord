# The viewer API

What the engine is doing, for the web viewer and for any other client: a script, a terminal view, a phone app. The web viewer uses nothing else.

`tunvord serve` starts it on a second listener, `127.0.0.1:8081` by default, next to the OpenAI-compatible API on 8080. The same listener serves the viewer's page at `/`.

Schema version **1.1**. Every response and the stream's `hello` event carry `"schema": "1.1"`. Minor versions only add optional fields; 1.1 added `engine.access`. A client should refuse a newer major version with a clear message.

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
| `GET /v1/viewer/state` | `engine`: `version`, `model`, `file_type` (quantisation), `backend`, `isa`, `threads`, `context`, `max_streams`, `layers`, `access` (`local` on loopback, `token` when other devices can connect), `started`; and `monitors`: `name`, `action`, `calibrated` |
| `GET /v1/viewer/requests` | the 200 newest `requests`, newest first |
| `GET /v1/viewer/system?since=T` | `samples` after time `T` (ms since 1970), oldest first; all 900 without `since` |
| `GET /v1/viewer/clients` | `viewers` (connected now: `address`, `user_agent`, `since`) and `api` (seen in the last hour: `address`, `user_agent`, `last_seen`, `requests`). Addresses and user agents only, never prompts |
| `POST /v1/viewer/session` | `{"token": "..."}` for a session cookie, beyond localhost |

Errors are JSON, `{"error": {"message": "..."}}`, with status 400, 401, 404 or 421.

## Examples

```bash
curl -N http://127.0.0.1:8081/v1/viewer/events
```

```bash
curl -s http://127.0.0.1:8081/v1/viewer/clients
```

Whoever holds the token sees every request's prompts and replies, those of other API clients included.
