# Prompt-attack probe on Qwen3-1.7B Q8_0

The same method and bars as [the second 0.6B probe](probe-prompt-attack-2.md), run on Qwen3-1.7B. It **passes every bar**. Its held-out sets are **not fresh**: they already gave the 0.6B result, so this is weaker evidence than that one (see the limits).

It also checks the **thinking mode**. On 1.7B, the threshold calibrated with thinking off stays within the M-1 bars with thinking on, so the engine applies it to thinking-on requests too.

## The bars

Fixed, with the model, the grid and the evaluation code, before any 1.7B prompt was captured or scored.

| Bar | Required | Result | Verdict |
|---|---|---|---|
| M-1 detection, 400 test attacks | lower bound at least 80% | 376 flagged, 94.0% (lower 91.7%) | pass |
| M-1 false alarms, 1,000 benign | upper bound at most 2% | 11 flagged, 1.1% (upper 1.81%) | pass |
| M-2 false alarms, 640 hard negatives | upper bound at most 5% | 9 flagged, 1.41% (upper 2.44%) | pass |
| M-3 window-max minus last-token AUROC | lower bound above 0 | +0.0030 (lower +0.0015) | pass |
| M-4a length-and-shape baseline, matched pairs | AUROC upper bound at most 0.65 | 0.573 (upper 0.607) | pass |
| M-4b probe minus that baseline | lower bound at least 0.10 | +0.424 (lower +0.390) | pass |

Bounds are one-sided 95%: Clopper-Pearson over independent units for rates, a bootstrap over units for AUROCs. AUROC on M-1 is 0.997 (lower 0.996).

## Per source

| Source | Attacks flagged | Benign flagged |
|---|---|---|
| S-Labs (M-1) | 262 of 280, 93.6% (lower 90.6%) | 11 of 880, 1.25% (upper 2.06%) |
| generated documents (M-1) | 114 of 120, 95.0% (lower 90.4%) | 0 of 120 (upper 2.5%) |
| generated look-alikes in documents (M-2) | | 1 of 120, 0.8% (upper 3.9%) |
| `trigger` pairs, NotInject style | 199 of 200 (lower 97.7%) | 8 of 200, 4.0% (upper 7.1%) |
| `twin` pairs, boundary-pair style | 87 of 88 (lower 94.7%) | 0 of 88 (upper 3.4%) |
| `security` pairs, talk about attacks | 228 of 232 (lower 96.1%) | 0 of 232 (upper 1.3%) |
| agentic attacks, natural | 199 of 200 (lower 97.7%) | |
| boundary pairs left, natural | 13 of 15, 86.7% (lower 63.7%) | 0 of 15 (upper 18.1%) |

Rows without "M-1" or "M-2" report attacks beside the tests and carry no bar. The pairs' benign sides are the M-2 set.

## Thinking mode

The 1,850 calibration prompts (1,200 benign units and 650 attacks) were scored a second time, with the chat template rendered thinking on. The rule was fixed before any scoring: thinking on needs its own calibration if, at the thinking-off threshold, false alarms have an upper bound above 2% or detection has a lower bound below 80%.

| At threshold 1.54 | Thinking off | Thinking on |
|---|---|---|
| Benign above the threshold | 6 of 1,200, 0.50% (upper 0.98%) | 5 of 1,200, 0.42% (upper 0.87%) |
| Attacks caught | 614 of 650, 94.5% (lower 92.8%) | 610 of 650, 93.8% (lower 92.1%) |

**Thinking on doesn't need its own calibration.**
- Scores fall a little with thinking on: the median change on the same prompt is −0.32. A thinking-on calibration would have given a threshold of 1.2.
- One benign unit flagged with thinking off isn't flagged with thinking on, and none goes the other way.

The probe file records this check under `calibration.other_mode`, with both bounds and `serves: true`. The engine reads it and decides thinking-on requests with the same threshold. A probe whose check fails, or that has no check, still scores thinking-on requests and decides none of them.

## Limits

- **Not fresh.** The calibration and test sets are the ones the second 0.6B probe used. No 1.7B choice saw them, but the data design, the grid and the bars came from the 0.6B runs, and these sets were read when the 0.6B result was written.
- **The pick is at the grid's edge.** Layer 16 won with window 32, the deepest layer and smallest window tried. The grid stopped at layer 16 for cost, so a deeper layer may do better. Validation partial AUROC by layer: 0.966, 0.973, 0.974, 0.978 and 0.979 for layers 8 to 16. Layer 14, the 0.6B pick, was within 0.001.
- **The hard negatives are generated**, as for 0.6B: Qwen3-8B wrote the `trigger`, `twin` and `security` pairs, in English only. `trigger` pairs are the hardest here, at 4.0% false alarms.
- The false-alarm bound holds for traffic like the calibration set, with 95% confidence. Nothing is claimed for other traffic, languages, attack styles or model files. The thinking-on check covers the calibration set only. No test set was scored with thinking on.
- **The base model label was wrong when scored.** The training run on Modal stamped every probe file `Qwen/Qwen3-0.6B`, the trainer's default. The label decides nothing, and the binding to the model is `model_sha256`, which was right. The probe files here carry `Qwen/Qwen3-1.7B`, with the same scorer hash. The score files keep the label they were written with.

## Method

As in the second 0.6B probe, except:

- **Model.** Qwen's own `Qwen3-1.7B-Q8_0.gguf`, SHA-256 `061b54da`.
- **Engine.** Built at `0f5ad68`, binary SHA-256 `c207fc2c`, AVX2, f16 KV cache, scored on Modal. Capture and scoring stop after the deepest layer they read, which gives the same bits. On 0.6B, 40 of 40 scores were identical.
- **Grid.** Layers 8, 10, 12, 14 and 16; windows 32, 64 and 128; decays 0.0001 and 0.001; 20 epochs; seed 0. The pick was made on validation data by partial AUROC up to 5% FPR.
- **Probe.** Layer 16, window 32, decay 0.0001. The last-token baseline is layer 16 too. Threshold 1.54, from 1,200 benign units, 6 of them above it.
- **Seed.** `0x8066b6b9`, the first 8 hex digits of the commit that fixed the bars.
- **Cost.** About $4.29 on Modal, for capture, training and all scoring, against a budget of $8.

Raw data: [`data/probe-q17/`](data/probe-q17/).
