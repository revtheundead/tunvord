# The control-vector fixture

`../qwen3-0_6b-happy.cvec.gguf` was made by llama.cpp's `llama-cvector-generator` (the version pinned in `cmake/toolchain.json`, built for the CPU) from Qwen3-0.6B Q8_0, with these two prompt files and its default PCA:

```bash
llama-cvector-generator -m qwen3-0_6b-q8_0.gguf -t 6 \
  --positive-file positive.txt --negative-file negative.txt \
  -o qwen3-0_6b-happy.cvec.gguf
```

The prompts are in Qwen3's chat format, eight happy and eight sad replies to the same questions. The file holds `direction.1` to `direction.27`, 1,024 floats each. Its sha256 is `bc3fc059d327fac5be5ffc656d1bbe8b2c3c6aba8b06ec412b9cda692a52fb3f`.
