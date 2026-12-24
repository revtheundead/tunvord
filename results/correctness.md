# Correctness

Does tunvord compute the same thing as the reference implementations? Yes, within the bars below. Each bar was fixed before its run.

## Against Hugging Face transformers

The same BF16 weights, fed the same 25,600 tokens (200 windows of 128, from five public-domain books in English, German, French, Spanish and Chinese), compared position by position. Run on 2026-12-01.

| | Bar | Qwen3-0.6B | Qwen3-1.7B |
|---|---|---|---|
| Top token, outside near-ties | agrees everywhere | agrees at all 25,578 | agrees at all 25,582 |
| Near-ties (top two logits within 0.001) | reported only | 22, none flipped | 18, one flipped |
| Largest logit difference | at most 0.05 | 0.00029 | 0.00053 |
| Lowest cosine similarity of any layer's residual stream | at least 0.99999 | 0.9999999966 | 0.9999999946 |

tunvord ran its scalar kernels with an F32 KV cache; transformers 5.24.1 and torch 2.15.0 ran in fp32 on CPU. The SIMD kernels give the same bits as the scalar ones, which the unit tests check. The books are pinned in `models.toml`, and the windows come from seed 1816795219. The code is `python/src/tunvord/correctness.py`.

CI repeats a small part of this, 20 windows of 64 tokens on Qwen3-0.6B, when a change could affect it.

## Quantised files

A quantised file loses some precision by design. The question is whether tunvord loses more than llama.cpp does with the same file. The measure is mean KL divergence from the BF16 model over 12,600 positions of the same text. A file passes if the upper 95% bound is at most 1.1 times llama.cpp's mean. Qwen3-0.6B, run on 2026-12-04 against llama.cpp v1.1.0.

| File | tunvord mean KL (upper bound) | llama.cpp mean KL | Limit | Top token agrees with BF16 | Verdict |
|---|---|---|---|---|---|
| Q8_0 | 0.00532 (0.00560) | 0.00547 | 0.00601 | 94.9% | pass |
| Q4_K_M | 0.1453 (0.1499) | 0.1450 | 0.1595 | 76.8% | pass |

A copy of the engine with a deliberate attention bug fails the Q8_0 limit 35 times over. llama.cpp splits the text itself, so its positions differ by up to 4 tokens by the end. The code is `python/src/tunvord/gate/output.py`.

## Control vectors

A control vector made by llama.cpp's tools gives the same replies in both engines: ten of ten greedy replies of 40 tokens were identical, over different scales and layer ranges (Qwen3-0.6B Q8_0, 2026-12-07).
