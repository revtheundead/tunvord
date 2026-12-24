# Changelog

All notable changes are recorded here, in the format of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). File formats and the viewer API carry their own schema versions, and each change to one is listed here.

## [Unreleased]

### Added

- The Monitors page shows, for a measured probe, the calibration set's harmless and attack scores with the threshold, the newest scores, the alarm history with filters, where the probe reads, its known gaps with examples, and a box to test a prompt when an engine is running.
- The static demo replays a recorded Chat conversation and a recorded Playground grid, made on Qwen3-1.7B, beside the recorded session. Both say they are recorded, and no model runs in the page.
- A streamed request can ask for prefill progress with `"tunvord": {"progress": true}`. Viewer API 1.5. Chat uses it to show how much of the prompt has been read.
- `serve`, `score` and `capture` check a pulled model's size and a pinned sample digest before loading it, and refuse a damaged or swapped file. `--verify` still hashes the whole file.
- The data behind the summarisation gap: 100 harmless summarisation prompts and their scores, in `data/known-gaps/summarisation/`.

### Changed

- The viewer has one page frame, its own set of controls in both themes, a type scale, and replies rendered as markdown. The Requests tab's token row is plain by default, with a switch for the confidence tint.
- The viewer's Inspect tab is now called Requests, so it isn't confused with the Inspect evaluation framework. Links to `#/inspect/...` still open it, and `g` then `r` goes there.
- Each viewer tab opens with the answer to its main question. Explanations sit behind a "?" beside what they explain, and advanced settings sit in sections that show how they are set while closed. On the Monitors page each monitor leads with one sentence on what it caught and wrongly flagged on its calibration set.
- **The committed probes moved.** A policy file that names `results/data/probe-m2b/prompt-attack-calibrated.probe.safetensors` must now name `data/probes/qwen3-0_6b/prompt-attack-calibrated.probe.safetensors`. The Qwen3-1.7B probe is in `data/probes/qwen3-1_7b/`, and the monitor gates' scores and the known gaps are under `data/` too. The files themselves are unchanged.
- `results/` holds three short pages: correctness, speed and monitor quality.
- A reply's thinking tokens can be folded into one column on the token axis.
- A new alarm is announced by a banner under the system strip, and motion in the viewer follows one set of rules, with reduced motion respected.

### Fixed

- The system strip names the CPU thermal zone whose temperature it shows, the hottest one.

## [0.1.0] - 2026-12-07

**An early pre-release.** This is the first build of tunvord with downloadable binaries. It is for trying the engine, the viewer and the playground, not for production: the HTTP API, the CLI flags and the file formats may still change between 0.x versions, and only Qwen3 models are supported. The binaries are static and run on Linux x86-64 and Arm64, and on Windows through WSL. Each file is signed with cosign and has a build provenance attestation; the README shows how to verify them.

### Added

- Static release binaries for Linux x86-64 and Arm64 with the viewer embedded, built on GitHub's runners, signed with cosign and attested.
- The viewer: a second listener (`127.0.0.1:8081` by default) serves a page with five tabs (Overview, Inspect, Monitors, Chat and Playground) and a documented viewer API (`viewer/API.md`), built for phones as well as desktops. Beyond localhost it asks for a token, printed by `serve` in the viewer's URL and as a QR code.
- The viewer API lists the connected clients (`GET /v1/viewer/clients`) and the newest requests, running ones included (`GET /v1/viewer/requests`), and streams them with a once-a-second `system` sample: decode and prefill rates, memory, the KV cache, CPU use and the process's counters.
- Inspect: each token's confidence and alternatives, the monitor's score per token and the span that caused an alarm, the residual stream's norm per layer, and labelling a request as a false alarm or a missed attack.
- Monitors: each monitor's probe, threshold and calibration, and whether a threshold also decides requests in the other thinking mode, when that was checked.
- Chat: replies tinted by the model's confidence, forks from any token to one of its alternatives, and edits and forks that keep the earlier reply as a branch. A reply can continue from a partial assistant message (`continue_final_message`).
- The Playground: ops that add a concept direction, switch off or scale chosen neurons, or carry activations over from another prompt, at chosen layers and positions, compared side by side with the unedited reply, with the first difference marked and the low-fluency strengths shaded for Qwen3-1.7B. Ops are saved as behaviour files, named by their sha256, and can apply to Chat.
- Concept directions are built with progress shown (`?progress=1`) and cached on disk per model file (`--concept-cache`, `--no-concept-cache`).
- Control vectors in llama.cpp's GGUF format: import with its scale and layer range, and export, tested byte for byte on a file made by llama.cpp's `cvector-generator`.
- A monitor's result says when an op changed the prompt it reads: its threshold isn't calibrated for edited prompts, so the request is marked uncalibrated rather than passed.
- Recorded sessions: `npm run record` saves one from a running engine, any viewer can replay it, and `npm run build:demo` builds a static demo page that replays one with no engine.
- A prompt-attack probe for Qwen3-1.7B, calibrated with thinking off and checked with thinking on.
- Qwen3-8B Q8_0 in `tunvord pull`.
- Qwen3 inference from GGUF files (BF16, Q8_0, Q6_K and Q4_K tensors), checked against Hugging Face transformers.
- AVX2 and NEON kernels (with Arm dot-product instructions where the CPU has them) for the matrix products and attention, bit-identical to the scalar reference.
- `tunvord capture` writes a model's hidden states for a file of prompts, and `tunvord score` scores prompts with a linear probe. Probe files are safetensors with a manifest; the engine checks them when it loads them.
- Python tools to build the prompt-attack data, train probes on the engine's activations and calibrate their thresholds with Hulder's `calibrate` (`tunvord.probes`).
- Monitors in `tunvord serve` (`--monitors`): a policy file names the probes to run and what their alarms do (log, flag, block or escalate to a judge model). Results and the cause span come back in the response's `tunvord` object.
- An audit log (`--audit-dir`), hash-chained, checked by `tunvord audit verify`.
- The monitor gate in CI, which compares rescored prompts bit for bit and runs `hulder check` on changed scores, and the output gate (`tunvord.gate.output`), mean KL and top-1 against BF16.
- An OpenAI-compatible HTTP server (`tunvord serve`), and `tunvord pull`, `verify` and `models`.
- Repository scaffold: CMake presets, pinned build tools, unit test and benchmark skeletons, the Python package and its reference harness, and CI.

[Unreleased]: https://github.com/revtheundead/tunvord/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/revtheundead/tunvord/releases/tag/v0.1.0
