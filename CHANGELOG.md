# Changelog

All notable changes are recorded here, in the format of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). File formats and the viewer API carry their own schema versions, and each change to one is listed here.

## [Unreleased]

### Added

- Qwen3 inference from GGUF files (BF16, Q8_0, Q6_K and Q4_K tensors), checked against Hugging Face transformers.
- AVX2 and NEON kernels (with Arm dot-product instructions where the CPU has them) for the matrix products and attention, bit-identical to the scalar reference.
- `tunvord capture` writes a model's hidden states for a file of prompts, and `tunvord score` scores prompts with a linear probe. Probe files are safetensors with a manifest; the engine checks them when it loads them.
- Python tools to build the prompt-attack data, train probes on the engine's activations and calibrate their thresholds with Hulder's `calibrate` (`tunvord.probes`).
- Monitors in `tunvord serve` (`--monitors`): a policy file names the probes to run and what their alarms do (log, flag, block or escalate to a judge model). Results and the cause span come back in the response's `tunvord` object.
- An audit log (`--audit-dir`), hash-chained, checked by `tunvord audit verify`.
- The monitor gate in CI, which compares rescored prompts bit for bit and runs `hulder check` on changed scores, and the output gate (`tunvord.gate.output`), mean KL and top-1 against BF16.
- An OpenAI-compatible HTTP server (`tunvord serve`), and `tunvord pull`, `verify` and `models`.
- Repository scaffold: CMake presets, pinned build tools, unit test and benchmark skeletons, the Python package and its reference harness, and CI.
