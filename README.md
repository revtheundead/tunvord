# tunvord

A C++ inference engine for CPUs (x86-64 and Arm64) that you can see inside and steer, with monitors whose false-alarm rates are calibrated.

**Status: early development.** The engine runs Qwen3 GGUF files and serves them over an OpenAI-compatible API. Its numerics match Hugging Face transformers. Q8_0, Q6_K, Q4_K and BF16 matrix products have AVX2 and NEON kernels, bit-identical to the scalar reference (`--isa scalar` runs the reference). There are no releases yet, and none of the monitors or the viewer.

## Building

The build tools are pinned and fetched by SHA-256 into `.cache/`. CI runs exactly these commands on Ubuntu 24.04, and local builds use an `ubuntu:24.04` container.

```bash
python3 scripts/toolchain.py fetch cmake ninja llvm
.cache/toolchain/cmake/bin/cmake --workflow --preset clang-debug
```

Presets: `gcc-debug` (GCC 14), `clang-debug` (the pinned LLVM Clang with libc++), `clang-asan` (Clang with AddressSanitizer and UndefinedBehaviorSanitizer), `clang-tsan` (Clang with ThreadSanitizer), `clang-fuzz` (the libFuzzer targets; `scripts/fuzz_smoke.sh` runs them) and `a53-qemu` (an aarch64 cross build whose tests run under QEMU emulating a Cortex-A53, the Raspberry Pi 3's core; it needs Ubuntu's `g++-14-aarch64-linux-gnu` and `qemu-user`). Each workflow preset configures, builds and runs the tests. `gcc-release` builds an optimised binary.

## Getting and serving a model

```bash
tunvord models                     # what tunvord can download
tunvord pull qwen3-0_6b-q8_0       # download over HTTPS, checked against its SHA-256 pin
tunvord serve --model qwen3-0_6b-q8_0 --port 8080
```

`pull` writes to `$TUNVORD_MODELS`, or `~/.cache/tunvord/models` by default. An interrupted download resumes where it stopped, and a file only gets its final name once its size and SHA-256 match the pin. `tunvord verify NAME|FILE` hashes a model again and compares it with its pin, or with `--sha256`. `serve --verify` does the same before loading. `--model` also takes a path to any GGUF file.

`tunvord serve --help` lists the options. The server listens on 127.0.0.1 by default. To listen beyond this machine you need an API key, from `--api-key-file` or `TUNVORD_API_KEY`, or the explicit `--insecure-no-auth`. Every request's `Host` must be a localhost name, an IP address, or a name given with `--allowed-host`, so a web page can't reach the server through DNS rebinding.

Endpoints:

- `POST /v1/chat/completions` and `POST /v1/completions`, whole or streamed (server-sent events ending with `data: [DONE]`);
- `GET /v1/models`, which lists the server's limits;
- `POST /tokenize`, `POST /detokenize` and `GET /health`.

A request field that changes the output but isn't supported yet, such as `tools` or `response_format`, gets a 400 that names it. Fields that are ignored are listed in the `x-tunvord-ignored` response header.

Thinking is off by default. Turn it on per request with `chat_template_kwargs.enable_thinking` or `reasoning_effort`, or for the server with `--thinking on`. The reasoning comes back in `reasoning_content`, or in `reasoning` with `--reasoning-field reasoning`. `thinking_token_budget` (or `reasoning_budget_tokens`) caps it, and when the budget runs out the engine closes the thinking block itself.

### Special tokens: chat and raw completions differ

On `/v1/chat/completions`, text inside messages is always ordinary text. A message that contains `<|im_start|>`, `<|im_end|>`, `<think>` or any other special token's text is tokenized as those characters, never as the special token. Only the chat template itself can write special tokens. So a user can't forge a system turn or close their own message by typing the markers. This guarantee covers the chat endpoint only.

On `/v1/completions` the prompt is raw text that the caller writes in full, and **special tokens written in it are parsed as special tokens**, as llama.cpp and vLLM do. Don't build a prompt for this endpoint by pasting untrusted text into a template: use the chat endpoint for that. `/tokenize` treats special-token text as ordinary text unless the request sets `parse_special: true`.

## Python tools

```bash
uv sync
uv run pytest
uv run tunvord-lab --version
```

The reference harness writes Hugging Face reference token ids and fp32 logits for the pinned Qwen3-0.6B, on CPU:

```bash
uv run --extra reference python -m tunvord.reference --model qwen3-0_6b
```

uv's managed Python ships its own OpenSSL. If downloads fail with `CERTIFICATE_VERIFY_FAILED`, point it at the system's CA bundle, for example `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`.

## Layout

- `src/<area>/`: one static library per area, with dependencies only pointing down: `kernels`, `gguf`, `tokenizer` and `chat` at the bottom, then `model`, then `observe` and `intervene`, `monitor`, `runtime`, `server` and `cli`.
- `tests/`, `bench/`: GoogleTest unit tests and Google Benchmark micro-benchmarks.
- `python/`: the `tunvord` Python package and the `tunvord-lab` command.
- `cmake/`, `scripts/`: build modules, pinned tools and repository checks.
- `results/`: benchmark and measurement results.

## Licence

Apache-2.0. See `LICENSE` and `NOTICE`. Third-party components are listed in `DEPENDENCIES.md`.
