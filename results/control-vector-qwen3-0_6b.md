# Control vectors: a llama.cpp vector in tunvord, Qwen3-0.6B

Whether a control vector made by llama.cpp's tools does the same thing in tunvord as in llama.cpp, with the same scale and layer range, and whether it survives import and export unchanged.

## The file

`tests/fixtures/qwen3-0_6b-happy.cvec.gguf`, made by llama.cpp's `llama-cvector-generator` from Qwen3-0.6B Q8_0 with eight happy and eight sad prompt pairs and its default PCA (`tests/fixtures/cvec-prompts/`). It holds `direction.1` to `direction.27`, 1,024 floats each.

## Run of 2026-12-07

- **Hardware:** Intel Core i7-9750H, 6 threads, in the `ubuntu:24.04` build container.
- **Software:** tunvord at the commit that adds control vectors; llama.cpp v1.1.0 (`171527522610`), built for the CPU with Clang.
- **Method:** greedy decoding (temperature 0), 40 tokens, thinking off, one fixed question. llama.cpp's `llama-completion` gets the prompt as tunvord's chat template renders it and the vector through `--control-vector-scaled FILE:SCALE` and `--control-vector-layer-range`; tunvord gets the file through `POST /v1/tunvord/behaviours` with `scale`, `layer_start` and `layer_end`.

| Scale | Layers | Same reply in both |
|---|---|---|
| none | | yes |
| 1, −1, 2, −2, 4, −4 | all | yes, all six |
| 3 | 10 to 20, 1 to 5, 20 to 27 | yes, all three |

All ten replies are identical, word for word, including the degenerate ones at ±4 (`data/control-vector-qwen3-0_6b-2026-12-07.txt`). Greedy replies can differ between two correct engines when two tokens are nearly tied; none did here.

**Round trip:** importing the file at scale 1 and exporting it with `GET /v1/tunvord/behaviours/<sha256>?format=gguf` gives back the same bytes (sha256 `bc3fc059…52fb3f`). The unit test `ControlVector.RoundTripsAFileMadeByLlamaCpp` checks the same in-process on every build.
