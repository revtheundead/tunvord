# Correctness: Qwen3-0.6B against transformers

tunvord's F32 compute on Qwen3-0.6B's BF16 weights, teacher-forced, against transformers in fp32 on CPU with the same weights.

## The bars

Fixed before the run, and not changed after it:

- The top token agrees with the reference's wherever the reference's top logit leads the second by at least 1e-3. Closer positions are near-ties, where summation order alone can flip the order, so they are reported, not failed.
- No logit differs from the reference's by more than 0.05.
- Every layer's residual stream has cosine similarity at least 0.99999 with the reference's.

## Run of 2026-12-01: passed

| | Result |
|---|---|
| Positions | 25,600 (200 windows of 128 tokens) |
| Top token | agrees at all 25,578 positions outside near-ties |
| Near-ties | 22, none flipped |
| Largest logit difference | 0.00029 |
| Lowest residual cosine | 0.9999999966 (Pride and Prejudice window at token 13,519, layer 11, position 114) |

Raw data: [`data/correctness-qwen3-0_6b-2026-12-01.json`](data/correctness-qwen3-0_6b-2026-12-01.json).

## Method

- **Text.** Five public-domain Project Gutenberg books, one each in English, German, French, Spanish and Chinese, pinned by SHA-256 in `models.toml`. Each book's text between Gutenberg's markers is tokenized whole with Qwen3's tokenizer from transformers, and 40 windows of 128 tokens are drawn from each book. The offsets come from seed `0x6c4a1853`, the first 8 hex digits of the hash that commit `cf2b310f38c53e9a825b08c507c813367d9a4b32` had in development. That commit fixed the text set before the run. Its hash is different in this repository, so the seed no longer shows in it. Both sides run on the same token ids, so this checks the model, not the tokenizer.
- **Weights.** Qwen/Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`. The BF16 GGUF (SHA-256 `b3314af7…`) was converted with llama.cpp v1.1.0; its tensors are byte-identical to the safetensors' BF16 values.
- **Engine.** `teacher_forced` built from commit `0be8cfc844db4ff419d27a15c4258cf8692f60b3` with GCC 14 (`gcc-release` preset, Ubuntu 24.04), SHA-256 `fad7d239…`. Scalar kernels, one thread per process, F32 KV cache.
- **Reference.** transformers 5.24.1 and torch 2.15.0+cpu, fp32, regenerated in the same run.
- **Hardware.** Modal CPU containers: 25 containers of 8 physical cores and 12 GiB each. Each verified every input's SHA-256 against its pin before starting, ran transformers on its 8 windows, then 8 engine processes in parallel, and compared in memory. Containers took 286 to 487 s, and the run took 519 s from start to finish.
- **Cost.** About $1.39 at Modal's standard CPU and memory rates (read 2026-12-01) for the containers' measured time. This excludes container start-up and the image build. The Modal dashboard has the billed figure.
- **Code.** `python/src/tunvord/remote/correctness.py` runs it; `python/src/tunvord/correctness.py` holds the comparison.
