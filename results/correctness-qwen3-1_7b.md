# Correctness: Qwen3-1.7B against transformers

tunvord's F32 compute on Qwen3-1.7B's BF16 weights, teacher-forced, against transformers in fp32 on CPU with the same weights. The same check as [Qwen3-0.6B's](correctness-qwen3-0_6b.md), with the same bars, text set and seed.

## The bars

Fixed before the run, and not changed after it:

- The top token agrees with the reference's wherever the reference's top logit leads the second by at least 1e-3. Closer positions are near-ties, where summation order alone can flip the order, so they are reported, not failed.
- No logit differs from the reference's by more than 0.05.
- Every layer's residual stream has cosine similarity at least 0.99999 with the reference's.

## Run of 2026-12-01: passed

| | Result |
|---|---|
| Positions | 25,600 (200 windows of 128 tokens) |
| Top token | agrees at all 25,582 positions outside near-ties |
| Near-ties | 18, one flipped |
| Largest logit difference | 0.00053 |
| Lowest residual cosine | 0.9999999946 (Les Misérables window at token 63,277, layer 11, position 124) |

Raw data: [`data/correctness-qwen3-1_7b-2026-12-01.json`](data/correctness-qwen3-1_7b-2026-12-01.json).

## Method

- **Text.** The same five public-domain Project Gutenberg books and the same 200 windows of 128 tokens as the Qwen3-0.6B run: seed `0x6c4a1853`, from the development hash of commit `cf2b310f38c53e9a825b08c507c813367d9a4b32`, which fixed the text set. Qwen3-1.7B uses the same tokenizer, so both models were checked on the same token ids.
- **Weights.** Qwen/Qwen3-1.7B at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. The BF16 GGUF (SHA-256 `6a096655…`) was converted with llama.cpp v1.1.0.
- **Engine.** `teacher_forced` built from commit `b05f4ca664983d82213e157415acd5ff2ea07ff3` with GCC 14 (`gcc-release` preset, Ubuntu 24.04), SHA-256 `fa0b9b5e…`. Scalar kernels, one thread per process, F32 KV cache.
- **Reference.** transformers 5.24.1 and torch 2.15.0+cpu, fp32, regenerated in the same run.
- **Hardware.** Modal CPU containers: 25 containers of 8 physical cores and 20 GiB each. Each verified every input's SHA-256 against its pin before starting, ran transformers on its 8 windows, then 8 engine processes in parallel, and compared in memory. Containers took 906 to 1,181 s. Modal preempted five containers and restarted them, so the run took 2,154 s from start to finish.
- **Cost.** $4.88 as Modal reported it ($3.43 CPU, $1.45 memory), against $4.09 for the containers' measured time at standard rates.
- **Code.** `python/src/tunvord/remote/correctness.py` runs it; `python/src/tunvord/correctness.py` holds the comparison.
