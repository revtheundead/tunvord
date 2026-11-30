# tunvord

A C++ inference engine for CPUs (x86-64 and Arm64) that you can see inside and steer, with monitors whose false-alarm rates are calibrated.

**Status: scaffold.** The repository layout, build, tests and CI are in place. There is no engine code yet, so nothing here runs a model.

## Building

The build tools are pinned and fetched by SHA-256 into `.cache/`. CI runs exactly these commands on Ubuntu 24.04, and local builds use an `ubuntu:24.04` container.

```bash
python3 scripts/toolchain.py fetch cmake ninja llvm
.cache/toolchain/cmake/bin/cmake --workflow --preset clang-debug
```

Presets: `gcc-debug` (GCC 14), `clang-debug` (the pinned LLVM Clang with libc++), and `clang-asan` (Clang with AddressSanitizer and UndefinedBehaviorSanitizer). Each workflow preset configures, builds and runs the tests.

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
