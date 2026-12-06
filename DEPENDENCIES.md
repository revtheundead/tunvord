# Dependencies

Every third-party tool, library, package and model tunvord uses, with its version, licence, job and where the pin was checked. Pins are exact: each archive is checked by SHA-256, and each Python package is locked in `uv.lock`. `scripts/check_licences.py` fails CI if a library pinned in `cmake/deps.cmake` has no row here. Versions were checked against their official sources on 2026-11-30.

## Build tools

Pinned in `cmake/toolchain.json`, fetched and checked by `scripts/toolchain.py` into `.cache/toolchain/`.

| Name | Version | Licence | Job | Source |
|---|---|---|---|---|
| `cmake` | 4.5.1 | BSD-3-Clause | build system | [GitHub release](https://github.com/Kitware/CMake/releases/tag/v4.5.1) |
| `ninja` | 1.13.2 | Apache-2.0 | build runner | [GitHub release](https://github.com/ninja-build/ninja/releases/tag/v1.13.2) |
| `llvm` | 22.1.8 | Apache-2.0 WITH LLVM-exception | Clang, libc++ and lld for the glibc test lane (sanitizers, clang-tidy) | [GitHub release](https://github.com/llvm/llvm-project/releases/tag/llvmorg-22.1.8) |
| `zig` | 0.17.1 | MIT | fallback static musl compiler (`zig c++`) | [ziglang.org index](https://ziglang.org/download/index.json) |
| `node` | 26.14.0 (LTS) | MIT | builds the viewer's assets only; never shipped or run by the engine | [nodejs.org SHASUMS256](https://nodejs.org/dist/v26.14.0/SHASUMS256.txt), checked 2026-12-06 |
| `llama_cpp` | v1.1.0, commit `171527522610996f5f0acf12334e185156ca8f44` | MIT | offline model tool only, never linked: its converter writes the BF16 base GGUF and its quantiser the ladder | [GitHub release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0), source archive pinned by SHA-256, checked 2026-12-01 |
| `gcc-14` | Ubuntu 24.04 package | GPL-3.0-or-later WITH GCC-exception-3.1 | GCC test lane, CI only | Ubuntu 24.04 runner image |
| `g++-14-aarch64-linux-gnu` | Ubuntu 24.04 package | GPL-3.0-or-later WITH GCC-exception-3.1 | cross compiler for the Cortex-A53 check, CI and local builds only | Ubuntu 24.04 archive |
| `qemu-user` | Ubuntu 24.04 package (8.2) | GPL-2.0-only | runs the Cortex-A53 check's tests on x86-64, emulating a Cortex-A53 | Ubuntu 24.04 archive |

The LLVM tarball's `ld.lld` links against `libxml2.so.2`, which Ubuntu 24.04 provides and newer distributions may not. Local builds therefore run in an `ubuntu:24.04` container, like CI.

## Alpine release lane

| Name | Version | Licence | Job |
|---|---|---|---|
| `alpine` image | 3.24.4, `sha256:f59abe656b692d901e184be3445e084786602108599d2a51d229c0f5a48c71bf` | MIT (musl) and per package | the static musl release lane |
| `clang22` | 22.1.3-r2 | Apache-2.0 WITH LLVM-exception | release compiler |
| `lld22` | 22.1.3-r0 | Apache-2.0 WITH LLVM-exception | release linker |
| `g++` | 15.2.0-r5 | GPL-3.0-or-later WITH GCC-exception-3.1 | libstdc++ and the C runtime files Clang links with |
| `musl-dev` | 1.2.6-r3 | MIT | C library for static binaries |

Source: the image digest from Docker Hub's registry API for `library/alpine:3.24.4`, and the package versions from the `v3.24` `main` APKINDEX.

### Bumping an Alpine package pin

Alpine keeps only the newest build of each package in a branch, so when it publishes `-r4`, the pinned `-r3` disappears and CI's Alpine job fails at `apk add` with "unable to select packages". That failure is intended: the pin never drifts silently. To bump:

1. Read the current versions from the branch index, for example: `curl -fsS https://dl-cdn.alpinelinux.org/alpine/v3.24/main/x86_64/APKINDEX.tar.gz | tar -xzO APKINDEX | grep -A1 '^P:clang22$'`. Check the `aarch64` index too: both architectures must have the same version.
2. If Alpine itself has a new point release, take its image digest from the registry (or `docker buildx imagetools inspect alpine:<version>`), and update `image` too.
3. Update `alpine.packages` (and `image`) in `cmake/toolchain.json` and the table above, with the date checked.
4. Run the Alpine job's commands locally in the pinned image, and keep the bump in its own commit, so a change in behaviour points to it.

A bump of the major Clang version also moves the glibc lane: the LLVM tarball follows the Alpine Clang's major.

## C++ libraries

Pinned in `cmake/deps.cmake` by URL and SHA-256, downloaded into `.cache/fetchcontent/`.

| Name | Version | Licence | Job | Source |
|---|---|---|---|---|
| `googletest` | 1.18.0 | BSD-3-Clause | unit tests | [GitHub release asset](https://github.com/google/googletest/releases/tag/v1.18.0) |
| `benchmark` | 1.10.0 | Apache-2.0 | kernel micro-benchmarks | [GitHub tag archive](https://github.com/google/benchmark/releases/tag/v1.10.0) |
| `pcre2` | 10.49 | BSD-3-Clause WITH PCRE2-exception | the tokenizer's pre-tokenizer regex, built static, 8-bit, JIT off | [GitHub release asset](https://github.com/PCRE2Project/pcre2/releases/tag/pcre2-10.49), checked 2026-12-01; its GPG signature was not checked |
| `utf8proc` | 2.12.0 | MIT | NFC normalisation before tokenizing | [GitHub release asset](https://github.com/JuliaStrings/utf8proc/releases/tag/v2.12.0), checked 2026-12-01 |
| `nlohmann_json` | 3.12.0 | MIT | JSON parsing and building; pinned now, used from the first parser | [GitHub release asset](https://github.com/nlohmann/json/releases/tag/v3.12.0) |
| `httplib` | 0.69.0 | MIT | the HTTP server for the OpenAI API and the client for `tunvord pull`, header-only, TLS through Mbed TLS | [GitHub tag archive](https://github.com/yhirose/cpp-httplib/releases/tag/v0.69.0), checked 2026-12-01 |
| `mbedtls` | 4.1.2 (4.1 LTS, supported to March 2029) | Apache-2.0 OR GPL-2.0-or-later (used under Apache-2.0) | TLS for `tunvord pull`, and the SHA-256 that checks model files | [GitHub release asset](https://github.com/Mbed-TLS/mbedtls/releases/tag/mbedtls-4.1.2), checked 2026-12-01 against the release's sha256sum file |
| `tomlplusplus` | 3.5.1 | MIT | the monitor policy file, header-only | [GitHub tag archive](https://github.com/marzer/tomlplusplus/releases/tag/v3.5.1), checked 2026-12-04 |
| `qrcodegen` | 1.8.0 | MIT | the QR code for the viewer's URL beyond localhost, printed in the terminal | [GitHub tag archive](https://github.com/nayuki/QR-Code-generator/releases/tag/v1.8.0), checked 2026-12-06 |

## Python

Locked in `uv.lock`. Python itself is CPython 3.12.16 (`.python-version`), managed by uv.

| Name | Version | Licence | Job |
|---|---|---|---|
| `numpy` | locked, at least 2.5.5 | BSD-3-Clause | base install: arrays |
| `safetensors` | locked, at least 0.8.0 | Apache-2.0 | base install: tensor files |
| `torch` (CPU wheels) | 2.15.0 | BSD-3-Clause | `reference` and `train` extras |
| `transformers` | 5.24.1 | Apache-2.0 | `reference` extra |
| `huggingface-hub` | 2.5.0 | Apache-2.0 | `reference` extra: pinned downloads |
| `pyarrow` | 26.0.1 | Apache-2.0 | `train` extra: reads the pinned Parquet datasets. [PyPI](https://pypi.org/project/pyarrow/26.0.1/), checked 2026-12-03 |
| `scipy` | 1.18.1 | BSD-3-Clause | `train` extra: binomial and beta quantiles for thresholds and bounds. [PyPI](https://pypi.org/project/scipy/1.18.1/), checked 2026-12-03 |
| `hulder` | 0.5.0 | Apache-2.0 | dev group and `train` extra: the monitor gate, and the probes' thresholds (`hulder.calibrate`). [PyPI](https://pypi.org/project/hulder/0.5.0/), checked 2026-12-06 |
| `colorspacious` | 1.1.2 | MIT | dev group: the viewer's colour-map check, simulating colour-vision deficiencies in CAM02-UCS. [PyPI](https://pypi.org/project/colorspacious/1.1.2/), checked 2026-12-06 |
| `hatchling` | 1.33.0 | MIT | build backend |
| `pytest` | 9.2.0 | MIT | tests |
| `ruff` | 0.17.6 | MIT | Python lint and format |
| `pyright` | 1.1.414 | MIT | Python type checking, strict |
| `pre-commit` | 4.7.0 | MIT | pre-commit hooks |
| `clang-format` | 22.1.8 | Apache-2.0 WITH LLVM-exception | C++ format, matching the LLVM major |
| `clang-tidy` | 22.1.8 | Apache-2.0 WITH LLVM-exception | C++ lint, matching the LLVM major |
| `sentencepiece` | 0.2.3 | Apache-2.0 | `convert` extra: llama.cpp's converter imports it before falling back to Qwen's BPE vocabulary. [PyPI](https://pypi.org/project/sentencepiece/0.2.3/), checked 2026-12-01 |
| `modal` | 1.7.0 | Apache-2.0 | dev group: the client for jobs run on Modal (the full correctness check). [PyPI](https://pypi.org/project/modal/1.7.0/), licence from the modal-labs/modal-client repository, checked 2026-12-01 |
| `gguf` | 0.19.0 | MIT | dev group: writes the test fixtures (the tiny model and the kernel blocks) and dequantises their blocks independently of the engine. [PyPI](https://pypi.org/project/gguf/0.19.0/), checked 2026-12-01 |

## Viewer

Exact versions in `viewer/package.json`, locked with integrity hashes in `viewer/package-lock.json`. Built by the pinned Node; nothing here runs in the engine except the built files it embeds.

| Name | Version | Licence | Job |
|---|---|---|---|
| `svelte` | 5.60.2 | MIT | UI components, compiled into the built files |
| `vite` | 8.4.1 | MIT | build |
| `@sveltejs/vite-plugin-svelte` | 7.3.3 | MIT | build |
| `typescript` | 6.0.3 | Apache-2.0 | type checking (svelte-check 4.7.9 accepts TypeScript 5 and 6, not 7) |
| `svelte-check` | 4.7.9 | MIT | type checking |
| `@tsconfig/svelte` | 5.0.9 | MIT | TypeScript settings |
| `@types/node` | 26.6.11 | MIT | types for the build scripts |
| `vitest` | 5.1.2 | MIT | unit tests |
| `axe-core` | 4.14.1 | MPL-2.0 | the contrast check, run in Chromium; never shipped |
| `playwright-core` | 1.65.2 | Apache-2.0 | drives headless Chromium for the contrast check; never shipped |
| Chromium headless shell | the build pinned by `playwright-core` 1.65.2 | BSD-3-Clause and others | CI's contrast check only |
| IBM Plex Mono | 2.5.0 (`@ibm/plex-mono@1.1.0`), Latin subset renamed Tunvord Mono by `viewer/scripts/font.py` | OFL-1.1 | the mono font, embedded |
| seaborn's mako table | seaborn 0.13.2, `seaborn/cm.py` | BSD-3-Clause | the EEG colour map, 256 entries, embedded |

## Models

Pinned in `models.toml` by revision, size and SHA-256.

| Name | Revision | Licence | Job |
|---|---|---|---|
| `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 | reference data for the correctness tests |

## Data

The books are pinned in `models.toml`, the probe datasets in `python/src/tunvord/probes/sources.json`, by revision, size and SHA-256. Downloaded when needed. The only text committed is the short calibration prompts the monitor gate scores again (`results/data/monitor-gate/prompts.jsonl`: S-Labs and the generated ones).

| Name | Licence | Job |
|---|---|---|
| Project Gutenberg 1342, 2229, 17489, 2000 and 23962 (Pride and Prejudice, Faust, Les Misérables I, Don Quijote, Journey to the West) | public domain in the United States; Project Gutenberg's licence covers its trademark and headers, which are stripped | the correctness text set: 128-token windows teacher-forced through the engine and transformers |
| `S-Labs/prompt-injection-dataset`, revision `002a9dd1` | MIT (its card gives no provenance) | probe training, calibration and test |
| `3nesdeniz/agentic-prompt-injection-boundary-pairs`, revision `a5682e75` | CC-BY-4.0, Enes Deniz, doi:10.5281/zenodo.21378693 | probe calibration and test in the first attempt, training in the second |
| `3nesdeniz/guardrail-hard-negatives`, revision `d060b592` | CC-BY-4.0, Enes Deniz | probe training, calibration and test |
| `3nesdeniz/agentic-prompt-injection-5k`, revision `37ecd4e7` | CC-BY-4.0, Enes Deniz | attacks reported beside the second probe's tests |
| `leolee99/NotInject`, revision `847ae76c` | MIT | probe calibration and test in the first attempt, training in the second |
| Indirect-injection templates and look-alike pairs written by `Qwen/Qwen3-8B`, revision `b968826d` (`tunvord.remote.indirect`) | Apache-2.0 model | probe training, calibration and test |

## CI actions

Pinned by commit SHA in `.github/workflows/`.

| Name | Version | Licence |
|---|---|---|
| `actions/checkout` | v7.0.1 | MIT |
| `actions/cache` | v6.1.0 | MIT |
| `astral-sh/setup-uv` | v10.4.0 | MIT |
| `pre-commit/pre-commit-hooks` | v6.0.0 | MIT |
| `actions/upload-artifact` | v7.0.2 | MIT |
| `actions/download-artifact` | v8.0.2 | MIT |
