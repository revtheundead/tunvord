# Raspberry Pi 4: Qwen3-0.6B Q4_K_M

Raspberry Pi 4 Model B Rev 1.5 (Cortex-A72, 905 MiB RAM, 64-bit OS), `tunvord serve` with 4 threads and NEON kernels, static binary (Zig, `aarch64-linux-musl`, Release). One run of three requests on 2026-12-03, not repeated. Raw data: `data/pi4-qwen3-0_6b-q4_k_m-2026-12-03.json`.

| Measure | Value |
|---|---|
| Time per new token | 134 ms (7.5 tokens/s): 33-token request minus 1-token request, over 32 tokens |
| 21-token prompt and 1 token | 1.91 s, at most 91 ms per prompt token |
| First request (24 prompt, 7 new tokens) | 8.1 s; about 5 s more than the later rate predicts. Reading the model in is the likely cause, not checked |
| Memory plan | 1 stream of 1,024 positions, from 678 MiB available |
| Server memory | 519 MB peak: 390 MB of model file, 129 MB of its own |
| Swap in use afterwards | 68 MiB, against 0 before. Whose pages they were wasn't recorded |
| Temperature, throttling | 52.5 to 56.9 C, `throttled=0x0`; a short run, not a sustained one |

The requests ended as `stop`, `length` and `length`. Reply texts aren't recorded here.
