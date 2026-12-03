# tunvord

tunvord is a CPU inference engine for language models, with an interactive playground for model internals and built-in safety monitoring. It is written from scratch in C++23 for x86-64 and Arm64.

**Status:** the engine works today. The monitoring and the playground are next and are not in this repository yet: see the [roadmap](#roadmap). There are no releases, so you build from source.

## What works today

- **Qwen3 GGUF models**, checked with Qwen3-0.6B and 1.7B, in BF16, Q8_0 and Q4_K_M files.
- **AVX2 and NEON kernels** for the Q8_0, Q6_K, Q4_K and BF16 matrix products and for attention's inner loops, chosen at start-up for the CPU. They return the same bits as the plain scalar reference, and tests check that bit for bit. The rest of the model is still scalar code.
- **Deterministic output.** The logits are the same bits for any number of threads, and on x86-64 and on Arm64 the same bits with SIMD or scalar kernels. Sampling is repeatable from a seed.
- **An OpenAI-compatible server**: chat and text completions, streaming, API keys, and limits fitted to the memory there is.
- **`tunvord pull` and `tunvord verify`**: downloads with resume, checked against pinned SHA-256 hashes.
- **Checked against Hugging Face transformers** on 25,600 positions each for Qwen3-0.6B and 1.7B (BF16 weights, scalar kernels).
- **A Raspberry Pi 4 with 1 GB** runs Qwen3-0.6B over the API.

## Quickstart

On Ubuntu 24.04. Other distributions need GCC 14, Python 3 and CA certificates. CMake and Ninja are pinned: the first `python3` command downloads them, checks their SHA-256 and unpacks them into `.cache/`.

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends ca-certificates curl g++-14 git python3
git clone https://github.com/revtheundead/tunvord.git
cd tunvord
```

Build the optimised binary:

```bash
python3 scripts/toolchain.py fetch cmake ninja
.cache/toolchain/cmake/bin/cmake --preset gcc-release
.cache/toolchain/cmake/bin/cmake --build --preset gcc-release --target tunvord
```

Download a model (640 MB) and serve it:

```bash
build/gcc-release/src/cli/tunvord pull qwen3-0_6b-q8_0
build/gcc-release/src/cli/tunvord serve --model qwen3-0_6b-q8_0
```

Then, in another terminal:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 32, "temperature": 0}'
```

`tunvord models` lists what `pull` can download.

## Measured results

Each page gives the hardware, the method and the raw data. Speeds are single runs unless the page says otherwise.

| What | Result | Page |
|---|---|---|
| Qwen3-0.6B BF16 against transformers, 25,600 positions | top token agrees at every position outside near-ties; largest logit difference 0.00029 | [correctness](results/correctness-qwen3-0_6b.md) |
| Qwen3-1.7B BF16 against transformers, 25,600 positions | the same; largest logit difference 0.00053 | [correctness](results/correctness-qwen3-1_7b.md) |
| Qwen3-0.6B Q4_K_M on a Raspberry Pi 4 | 7.5 tokens/s | [Raspberry Pi 4](results/pi4-qwen3-0_6b-q4_k_m.md) |
| Qwen3-0.6B Q8_0 on a Neoverse-N2 cloud runner, 2 threads | 23.9 tokens/s | [decode speed](results/decode-qwen3-0_6b-q8_0.md) |
| Qwen3-1.7B BF16 on a Core i7-9750H laptop, 3 threads | 4.59 tokens/s | [decode speed](results/decode-qwen3-1_7b-bf16.md) |
| SIMD kernels against the scalar reference | every kernel | [AVX2](results/kernels-avx2.md), [NEON](results/kernels-neon.md) |

## Roadmap

1. **Monitoring.** Probes that read the model's activations while it generates, thresholds calibrated to a false-alarm rate, an audit log, and actions on an alarm. The rest of the SIMD kernels.
2. **Viewer and playground.** A web app for phone and desktop that shows what happens inside the model, shows why an alarm fired, and lets you steer the model.
3. **Performance and release.** Continuous batching, prefix caching, thread scaling, tool calling and the first release.

## Serving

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

## Building and testing

CI builds and tests on Ubuntu 24.04 with pinned tools. The Clang presets use the pinned LLVM, which needs Ubuntu 24.04's `libxml2.so.2`:

```bash
python3 scripts/toolchain.py fetch cmake ninja llvm
.cache/toolchain/cmake/bin/cmake --workflow --preset clang-debug
```

Presets: `gcc-debug` (GCC 14), `clang-debug` (the pinned LLVM Clang with libc++), `clang-asan` (Clang with AddressSanitizer and UndefinedBehaviorSanitizer), `clang-tsan` (Clang with ThreadSanitizer), `clang-fuzz` (the libFuzzer targets; `scripts/fuzz_smoke.sh` runs them) and `a53-qemu` (an aarch64 cross build whose tests run under QEMU emulating a Cortex-A53, the Raspberry Pi 3's core; it needs Ubuntu's `g++-14-aarch64-linux-gnu` and `qemu-user`). Each workflow preset configures, builds and runs the tests. `gcc-release` builds an optimised binary.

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
